import argparse
import csv
import io
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path
from statistics import mean

from hw04 import (GROUP, N_TASKS, atomic, fetch, load_json, require_t4, rows,
                  save_json, write_rows)
from score import compare, extract_answer, score

NAMES = ("base", "dpo", "dpo_beta", "grpo")


def run(*args):
    print("Running", *args, flush=True)
    subprocess.run([sys.executable, "-u", *map(str, args)], check=True)


def prediction(root, name, split):
    output = root / f"{split}_answers_{name}.jsonl"
    source = Path("data") / ("dev.jsonl" if split == "dev" else "test_inputs.jsonl")
    adapter = "none" if name == "base" else str(root / f"adapter_{name}")
    if not output.exists():
        run("predict.py", "--adapter", adapter, "--input", source, "--output", output)
    preds, lengths, refs = rows(output), rows(output.with_suffix(".lengths.jsonl")), rows(source)
    ids = [r["id"] for r in refs]
    if any([r["id"] for r in dataset] != ids for dataset in (preds, lengths)):
        raise ValueError(f"Incomplete predictions or token counts: {output}")
    if any(extract_answer(p["text"]) != p["answer"] for p in preds):
        raise ValueError(f"Answer field mismatch: {output}")
    return preds, mean(r["tokens"] for r in lengths)


def analyze(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ref = rows("data/dev.jsonl")
    pairs = load_json(root / "collection.json")
    metrics, table, resources, audit = {}, [], {}, {}
    for name in NAMES:
        pred, length = prediction(root, name, "dev")
        res = score(pred, ref)
        metrics[name] = res
        stats = load_json(root / f"{name}.json") if name != "base" else {}
        resources[name] = stats
        table.append(dict(name=name, method=name.split("_")[0], generations=stats.get("generations", 0),
                          train_minutes=round(stats.get("train_minutes", 0), 2),
                          dev_accuracy=round(res["accuracy"], 6), mean_answer_tokens=round(length, 2)))
        # Inspect positive-reward outputs that offer no substantial text before the marker.
        correct = [p for p in pred if res["correct"][p["id"]]]
        suspects = [p["id"] for p in correct if len(p["text"].partition("####")[0].split()) < 4]
        audit[name] = dict(correct=len(correct), short_correct=suspects)
    if any(r["generations"] != GROUP * N_TASKS for r in table[1:]):
        raise ValueError("Generation budgets differ")
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(table[0]))
    writer.writeheader()
    writer.writerows(table)
    atomic(root / "experiments.csv", buf.getvalue().encode())
    history = load_json(root / "reward_history.json")
    steps = [r["step"] for r in history]
    rewards = [r["reward"] for r in history]
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    ax.plot(steps, rewards, color="#a6b9cc", lw=1, label="Step mean")
    ax.plot(steps, [mean(rewards[max(0,i-9):i+1]) for i in range(len(steps))],
            color="#134e69", lw=2, label="Trailing 10-step mean")
    ax.set(xlabel="Optimizer step", ylabel="Mean numeric reward", ylim=(-0.03, 1.03))
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.savefig(root / "reward_curve.png", dpi=170)
    plt.close(fig)
    test_format = {}
    for name in ("base", "dpo", "grpo"):
        test, _ = prediction(root, name, "test")
        test_format[name] = sum(p["answer"] is not None for p in test) / len(test)
    paired = {n:compare(metrics[n], metrics["base"]) for n in NAMES[1:]}
    save_json(root / "analysis.json", dict(table=table, resources=resources, audit=audit,
                                          paired_tests=paired, test_format=test_format, collection=pairs))
    strongest = max(("dpo", "grpo"), key=lambda n:metrics[n]["accuracy"])
    pred = rows(root / f"dev_answers_{strongest}.jsonl")
    errors = [dict(id=r["id"], question=r["question"], reference=r["solution"],
                   generated=p["text"], answer=p["answer"]) for r, p in zip(ref, pred, strict=True)
              if not metrics[strongest]["correct"][r["id"]]]
    write_rows(root / "dev_errors.jsonl", errors)
    report = ["# DPO и GRPO на GSM8K", "",
              "На 256 задачах train сравнивались два адаптера Qwen3.5-0.8B с рангом 8, "
              "α=16 и dropout 0. Базовые веса заморожены. При генерации обучающих решений "
              "температура 0,8 и top-p 0,95. Во всех оценках декодирование жадное, лимит 256 "
              "новых токенов. Промпт требует коротких вычислений и последней строки с ####.",
              "", f"Из {pairs['generations']} генераций получено {pairs['pairs']} пар. Первая "
              "верная и первая неверная попытки в смешанной группе образуют одну пару. "
              "DPO обучался одну эпоху, β=0,1. Абляция β=0,3 использовала те же пары. "
              "GRPO с четырьмя решениями на вопрос и β=0 получал единицу за верное число "
              "после маркера. Скорость обучения в обоих методах 0,00002.", "",
              "| Модель | Точность dev | Токенов на ответ | Обучение, мин | Пик GPU, ГиБ |",
              "|---|---:|---:|---:|---:|"]
    for r in table:
        n = r["name"]
        peak = f"{resources[n]['peak_gib']:.2f}" if n != "base" else "—"
        report.append(f"| {n} | {r['dev_accuracy']:.2%} | {r['mean_answer_tokens']:.1f} | "
                      f"{r['train_minutes']:.1f} | {peak} |")
    report += ["", f"Сбор пар занял дополнительно {pairs['minutes']:.1f} мин. GPU — "
               f"{resources['grpo']['gpu']}. По отношению к базовой модели на 300 задачах dev:"]
    for n, result in paired.items():
        report.append(f"- {n}: изменение {result['delta']*100:+.2f} п.п., верно только с адаптером "
                      f"{result['only_new']}, только базой {result['only_base']}, точный двусторонний "
                      f"тест Макнемара p={result['p_value']:.4f}.")
    delta_beta = (metrics["dpo_beta"]["accuracy"] - metrics["dpo"]["accuracy"]) * 100
    report += ["", f"Изменение β с 0,1 до 0,3 изменило точность DPO на {delta_beta:+.2f} п.п. "
               f"Разность GRPO − DPO при равном бюджете составила "
               f"{100*(metrics['grpo']['accuracy']-metrics['dpo']['accuracy']):+.2f} п.п.",
               "", "![Награда по шагам GRPO](reward_curve.png)", "",
               "Доля тестовых ответов с числом после маркера: " +
               ", ".join(f"{n} {v:.2%}" for n, v in test_format.items()) + ".", "",
               "## Проверка награды", "",
               "Проверка выделяет верные ответы с менее чем четырьмя словами до маркера. "
               "Это признак для ручного просмотра: короткое уравнение тоже может быть решением."]
    report += [f"- {n}: {len(a['short_correct'])} из {a['correct']} верных на dev."
               for n, a in audit.items()]
    report += ["", f"## Примеры ошибок {strongest} на dev", ""]
    for e in errors[:5]:
        clean = lambda s: re.sub(r"\s+", " ", s).strip()
        report += [f"**{e['id']}**. {clean(e['question'])}", "",
                   f"Ответ модели: {clean(e['generated'])}", "",
                   f"Эталонное решение: {clean(e['reference'])}", ""]
    report += ["## Использование ИИ", "", "Codex использовался при подготовке кода, "
               "организации экспериментов и составлении отчёта. Числа в таблице и на графике "
               "рассчитаны из сохранённых результатов запуска.", ""]
    atomic(root / "report.md", "\n".join(report).encode())


def archive(root):
    dest = root / "hw04_results.zip"
    tmp = dest.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=2) as z:
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix in {".zip", ".tmp"} or "logs" in path.relative_to(root).parts:
                continue
            z.write(path, path.relative_to(root))
    os.replace(tmp, dest)
    print("Checkpoint archive:", dest, flush=True)


def main(root):
    require_t4()
    fetch()
    root.mkdir(exist_ok=True, parents=True)
    settings_path = Path(__file__).with_name("inference.json")
    settings = load_json(settings_path) if settings_path.is_file() else {"style":"plain", "batch_size":16}
    run_settings = root / "inference.json"
    if run_settings.is_file() and load_json(run_settings) != settings:
        raise ValueError(f"{root} already contains results with different inference settings.")
    if not run_settings.is_file() and any(root.glob("*_answers_*.jsonl")) and settings["style"] != "plain":
        raise ValueError("This checkpoint contains predictions from an earlier prompt. "
                         "Start in a fresh directory or restore just the adapters, pairs and training statistics.")
    save_json(run_settings, settings)
    for stage in ("pairs", "dpo", "grpo", "dpo_beta"):
        done = root / ("collection.json" if stage == "pairs" else f"{stage}.json")
        if not done.exists():
            run("train.py", stage, "--root", root)
        archive(root)
    for name in NAMES:
        prediction(root, name, "dev")
        if name != "dpo_beta":
            prediction(root, name, "test")
        archive(root)
    analyze(root)
    archive(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results"))
    args = parser.parse_args()
    main(args.root.resolve())
