"""Run the HW03 comparisons, select on dev, and export submission artifacts."""
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from hw03 import CONFIGS, compact, fetch_data, load_rows, require_gpu
from score import score
from train import SAMPLE_SIZE

ROOT = Path(__file__).resolve().parent
BASELINES = ("zero_shot", "three_shot")
FIELDS = ("name", "trainable_params", "train_minutes", "peak_memory_gb", "dev_accuracy")


def command(*args):
    subprocess.run([sys.executable, "-u", *map(str, args)], check=True)


def cached_predict(adapter, source, output, shots=0):
    if not output.exists():
        command("predict.py", "--adapter", adapter, "--input", source, "--output", output,
                "--shots", shots)
    predictions = load_rows(output)
    if [r["id"] for r in predictions] != [r["id"] for r in load_rows(source)]:
        raise ValueError(f"IDs do not match {source}: {output}")
    return predictions


def save_csv(path, stats):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(stats.values())


def variant(name):
    return name.split("/")[0]


def errors_for_report(dev, preds, detail):
    # Round-robin across error types; within a type prefer short, readable examples.
    by_id = {r["id"]: r for r in dev}
    pred_by_id = {r["id"]: r["calls"] for r in preds}
    groups = {}
    for row in detail:
        if not row["correct"]:
            groups.setdefault(row["reason"], []).append(by_id[row["id"]])
    for items in groups.values():
        items.sort(key=lambda r: len(r["query"]) + len(compact(r["answers"])), reverse=True)
    selected = []
    while len(selected) < 5 and any(groups.values()):
        for reason, items in groups.items():
            if items and len(selected) < 5:
                row = items.pop()
                got = pred_by_id[row["id"]]
                selected.append((row, got, reason))
    return selected


def error_note(row, got):
    expected = row["answers"]
    if got is None:
        return "Генерация не прошла проверку формата списка вызовов."
    if not expected:
        return "Для запроса нет нужного инструмента. Модель всё равно выбрала " + ", ".join(
            call["name"] for call in got) + "."
    if not got:
        return "Модель пропустила доступный вызов " + ", ".join(c["name"] for c in expected) + "."
    names = sorted(c["name"] for c in expected)
    actual = sorted(c["name"] for c in got)
    if names != actual:
        return f"Ожидались функции {', '.join(names)}, модель выбрала {', '.join(actual)}."
    if len(expected) == 1:
        want, have = expected[0]["arguments"], got[0]["arguments"]
        keys = sorted(k for k in set(want) | set(have) if compact(want.get(k)) != compact(have.get(k))
                      or (k in want) != (k in have))
        return "Функция выбрана верно. Расхождение в аргументах " + ", ".join(keys) + "."
    return "Имена и число вызовов совпали. Различие в наборах аргументов видно при сравнении JSON."


def write_report(dest, stats, metrics, winner, finalists, dev, preds, agreement, valid_test):
    chosen = stats[winner]
    rank, alpha, scope, quantized = CONFIGS[variant(winner)]
    results = metrics[winner]
    lines = ["# Вызов инструментов с Qwen3.5-0.8B", "", "## Метод", "",
             f"Для каждого адаптера выбраны одни и те же {SAMPLE_SIZE} строк из train (seed 42). "
             "В 20% выбранных строк удалены все "
             "эталонные функции, а хотя бы один посторонний инструмент сохранён. Цель для них — []. "
             f"После фильтра длины до 1536 токенов осталось {chosen['retained']} строк. "
             "Обучение шло только на токенах JSON-ответа и завершающем токене. "
             "В базовых замерах использованы ноль или три фиксированных примера из train.",
             "", "Системная инструкция задаёт JSON-массив с полями name и arguments и допускает []. "
             "Пользовательская часть содержит список инструментов с описаниями и запрос. "
             "Использован чат-шаблон модели с отключённым thinking. Декодирование жадное, "
             "предел ответа 256 токенов, оценка точного совпадения официальным score.py.",
             "", "## Результаты на dev", "",
             "| Вариант | Параметры адаптера | Обучение, мин | Пик, ГиБ | Точность |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for key, row in stats.items():
        lines.append(f"| {key} | {row['trainable_params']:,} | {row['train_minutes']:.2f} | "
                     f"{row['peak_memory_gb']:.2f} | {row['dev_accuracy']:.1%} |")
    lines += ["", "Для базовых вариантов три ресурсных столбца относятся к обучению и равны нулю. "
              "У адаптеров время измерено от первого обучающего батча, пик — выделенная CUDA-память PyTorch.",
              "", "Разности точности на тех же 300 примерах (в процентных пунктах):"]
    for label, left, right in (
        ("Расширение attention до всех линейных слоёв", "lora8_attn", "lora8_all"),
        ("Рост ранга с 8 до 16 при α/r = 2", "lora8_all", "lora16_all"),
        ("Снижение α с 32 до 16 при r = 16", "lora16_all", "lora16_alpha16"),
        ("Четырёхбитная база NF4 при тех же r и α", "lora16_all", "qlora16_all"),
    ):
        a, b = stats[left + "/full"], stats[right + "/full"]
        lines.append(f"- {label}: изменение точности {(b['dev_accuracy']-a['dev_accuracy'])*100:+.2f} п.п., "
                     f"изменение пиковой памяти {b['peak_memory_gb']-a['peak_memory_gb']:+.2f} ГиБ.")
    lines += ["", f"Сначала сравнивались конечные веса всех вариантов. У лучшего из них проверены "
              f"обе сохранённые точки: {finalists[0]} ({stats[finalists[0]]['dev_accuracy']:.1%}) "
              f"и {finalists[1]} ({stats[finalists[1]]['dev_accuracy']:.1%}). "
              f"Итог — {winner}, r={rank}, α={alpha}, матрицы {scope}, "
              f"NF4 {'включена' if quantized else 'выключена'}, {chosen['updates']} обновлений. "
              "AdamW, постоянный шаг 0.0002, эффективный батч 16, одна реализация с seed 42.",
              "", f"Имена функций совпали на {results['name_accuracy']:.1%} dev. "
              f"Точность с инструментом {results['by_group']['с инструментом'][0]:.1%}, "
              f"без инструмента {results['by_group']['без инструмента'][0]:.1%}. "
              f"На тесте разобрано {valid_test:.1%}. После повторной загрузки адаптера на "
              f"50 тестовых запросах совпало {agreement:.1%} предсказаний. Эталоны теста закрыты.",
              "", "## Ошибки на dev", ""]
    for row, got, reason in errors_for_report(dev, preds, results["details"]):
        lines += [f"**{row['id']}**. {row['query']}  ", f"Эталон: `{compact(row['answers'])}`.  ",
                  f"Ответ: `{compact(got)}`.  ", f"{reason.capitalize()}. {error_note(row, got)}", ""]
    lines += ["## Оборудование и помощь ИИ", "",
              f"Устройство {chosen['gpu']}, PyTorch {chosen['torch_version']}, CUDA {chosen['cuda_version']}. "
              "OpenAI Codex подготовил код экспериментов, проверки и текст отчёта по журналам запусков."]
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    os.chdir(ROOT)
    require_gpu()
    fetch_data()
    source_files = ("hw03.py", "train.py", "predict.py", "requirements.txt", "score.py")
    fingerprint = hashlib.sha256(b"".join(Path(f).read_bytes() for f in source_files)).hexdigest()[:12]
    runs = Path(os.environ.get("HW03_RUNS", "runs")).resolve() / fingerprint
    runs.mkdir(parents=True, exist_ok=True)
    dev_path, test = Path("data/dev.jsonl"), Path("data/test_inputs.jsonl")
    dev = load_rows(dev_path)
    stats, metrics = {}, {}

    def evaluate(key, adapter, shots=0):
        output = runs / (key.replace("/", "_") + "_dev.jsonl")
        preds = cached_predict(adapter, dev_path, output, shots)
        metrics[key] = score(preds, dev)
        resource = ({"trainable_params": 0, "train_minutes": 0, "peak_memory_gb": 0}
                    if adapter == "none" else json.loads((adapter / "training.json").read_text()))
        stats[key] = dict(resource, name=key, dev_accuracy=metrics[key]["accuracy"])
        print(f"{key}: dev exact match {stats[key]['dev_accuracy']:.2%}", flush=True)
        save_csv(runs / "experiments.csv", stats)
        return preds

    for name, shots in zip(BASELINES, (0, 3)):
        evaluate(name, "none", shots)
    cached_predict("none", test, runs / "test_answers_base.jsonl")
    for name in CONFIGS:
        folder = runs / name
        if not (folder / "full/training.json").exists():
            command("train.py", "--config", name, "--output", folder)
        evaluate(name + "/full", folder / "full")
    full = max((key for key in stats if key.endswith("/full")), key=lambda key: stats[key]["dev_accuracy"])
    half = variant(full) + "/half"
    evaluate(half, runs / half)
    winner = max((half, full), key=lambda key: stats[key]["dev_accuracy"])
    adapter = runs / winner
    preds = load_rows(runs / (winner.replace("/", "_") + "_dev.jsonl"))
    # Store selection-dependent products under the chosen checkpoint.
    final = adapter / "submission"
    final.mkdir(exist_ok=True)
    test_preds = cached_predict(adapter, test, final / "test_answers.jsonl")
    check_rows = load_rows(test)[::10]
    check = final / "check_inputs.jsonl"
    check.write_text("".join(compact(r) + "\n" for r in check_rows), encoding="utf-8")
    repeats = cached_predict(adapter, check, final / "check_answers.jsonl")
    original = {r["id"]: r["calls"] for r in test_preds}
    agreement = sum(compact(r["calls"]) == compact(original[r["id"]]) for r in repeats) / len(repeats)
    valid_test = sum(r["calls"] is not None for r in test_preds) / len(test_preds)
    print(f"Test valid: {valid_test:.2%}; reproducibility on 50 inputs: {agreement:.2%}", flush=True)
    report = final / "report.md"
    write_report(report, stats, metrics, winner, (half, full), dev, preds, agreement, valid_test)
    for src in [runs / "test_answers_base.jsonl", final / "test_answers.jsonl", runs / "experiments.csv", report]:
        shutil.copy2(src, ROOT / src.name)
    (ROOT / "adapter").mkdir(exist_ok=True)
    adapter_files = ("adapter_config.json", "adapter_model.safetensors", "hw03_inference.json", "training.json")
    for file in adapter_files:
        shutil.copy2(adapter / file, ROOT / "adapter" / file)
    with zipfile.ZipFile("hw03_results.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for file in ("report.md", "experiments.csv", "test_answers.jsonl", "test_answers_base.jsonl"):
            archive.write(file)
        for file in adapter_files:
            archive.write(Path("adapter") / file)
    print(f"Exported hw03_results.zip, selected {winner}.", flush=True)
    if agreement < .90 or valid_test < .95:
        raise SystemExit("Архив сохранён. Проверьте долю разобранных ответов и воспроизводимость по критериям ДЗ.")


if __name__ == "__main__":
    main()
