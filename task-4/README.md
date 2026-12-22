# DPO и GRPO на GSM8K

Для подготовки домашнего задания пользовался ИИ.

[Отчёт](report.md) · [Таблица экспериментов](experiments.csv) · [Кривая награды GRPO](reward_curve.png)

- [Базовая модель](test_answers_base.jsonl)
- [Адаптер DPO](test_answers_dpo.jsonl)
- [Адаптер GRPO](test_answers_grpo.jsonl)

## Повторить на бесплатной T4

Откройте [colab.ipynb](colab.ipynb) в Google Colab, подключитесь к Т4 и нажмите «Выполнить все». Ноутбук проверит GPU, создаст файлы проекта в `/content/task-4`, установит зависимости и скачает данные. Базовая модель — `Qwen/Qwen3.5-0.8B`, ревизия `2fc06364715b967f1860aea9cf38778875588b17`. Ревизия данных и их контрольные суммы заданы в [hw04.py](hw04.py). [Условие и данные курса](https://github.com/Dustin-RS/LLM_MIPT/tree/mipt_26f/homeworks/hw04_dpo_grpo).

По умолчанию результаты лежат в `/content/hw04_results`. После каждого этапа обновляется архив `hw04_results.zip`, в конце открывается его скачивание. Если нужно продолжить в новой сессии, загрузите сохранённый архив в `/content/hw04_results.zip` перед запуском. В первой ячейке также можно включить запись в Google Диск.

## Команды в среде Colab

Выполняйте команды из каталога решения. В `results/` лежат метрики и ответы на dev для отчёта. Команды ниже записывают новый эксперимент в `runs/`, чтобы при повторном обучении заново получить ответы на dev. Во всех трёх обучающих прогонах использовалась одна выборка из 256 задач с seed 42. Для DPO и абляции используются одни и те же 142 пары.

```bash
python -m pip install -r requirements.txt
python hw04.py
python train.py pairs --root runs
python train.py dpo --root runs
python train.py grpo --root runs
python train.py dpo_beta --root runs
python experiment.py --root runs
python check_replay.py --root runs
python score.py --pred runs/dev_answers_grpo.jsonl --ref data/dev.jsonl --base runs/dev_answers_base.jsonl
```

Команда `python experiment.py --root runs` сама выполнит пропущенные этапы, включая обучение. Скрипт сохраняет ответы, их длины, таблицу и график в выбранный каталог. Значение `train_minutes` в CSV охватывает вызов обучения. Дополнительное время сбора пар приведено в отчёте.

## Получить ответы из готовых весов

Распакуйте `adapter_dpo.zip` и `adapter_grpo.zip` в текущий каталог. Внутри каждого архива есть папка одноимённого адаптера. Команды запускаются на T4 после установки зависимостей и скачивания данных.

```bash
python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl
python predict.py --adapter adapter_dpo --input data/test_inputs.jsonl --output test_answers_dpo.jsonl
python predict.py --adapter adapter_grpo --input data/test_inputs.jsonl --output test_answers_grpo.jsonl
python score.py --pred results/dev_answers_grpo.jsonl --ref data/dev.jsonl --base results/dev_answers_base.jsonl
```

`--adapter` принимает также идентификатор адаптера на Hugging Face Hub. Одинаковые для всех моделей настройки инференса загружаются из [inference.json](inference.json). Скрипт пишет рядом с ответами длину каждого продолжения в токенах, исключая EOS и паддинг. После распаковки весов в корень проекта команда `python check_replay.py --root .` повторяет инференс на 48 случайных тестовых задачах с seed 2026 и записывает числа совпадений в `replay.json`. [Результаты проверки для отчёта](results/replay.json).

## Выбор протокола на dev

В итоговом варианте модель получает 192 токена на решение. Если число после `####` отсутствует, модель видит свой черновик и получает до 64 токенов на завершение расчёта. Если после этого число всё ещё отсутствует, а до общего лимита осталось хотя бы 18 токенов, отдельная просьба записать результат в виде `#### <число>` получает до 16 токенов. В JSONL записаны все продолжения в порядке генерации.

Чтобы повторить сравнение первых трёх протоколов отдельно, скопируйте в каталог `plain` обученные адаптеры и файлы `collection.json`, `pairs.jsonl`, `reward_history.json`, `dpo.json`, `dpo_beta.json` и `grpo.json`. Исходные ответы на dev при необходимости сгенерирует сам скрипт.

```bash
python evaluate_prompt.py --root plain --output worked --candidate worked --dev-only
python evaluate_prompt.py --root plain --output finish --candidate finish --previous worked
```

При сравнении первых трёх вариантов скрипт проверяет долю распознаваемых чисел на 300 размеченных задачах dev. Среди вариантов, достигающих 95% у обоих основных адаптеров, выбирается тот, у которого выше средняя точность этих адаптеров. Последнее уточнение формата и результаты повторной генерации описаны в отчёте. [Метрики вариантов](results/prompt_comparison.json).
