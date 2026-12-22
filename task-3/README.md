# LoRA для вызова инструментов

Ссылка на опубликованный адаптер: [LoRA-адаптер](https://github.com/kvkucherov/llm-homework/releases/tag/task-3)

`Qwen/Qwen3.5-0.8B` возвращает JSON-массив вызовов для запроса и переданного списка инструментов. Данные и официальный `score.py` взяты из [материалов курса](https://github.com/Dustin-RS/LLM_MIPT/tree/6bd8165e1b533c07225363bdc9271e70e660ed25/homeworks/hw03_lora_tools). Исходный датасет — [Salesforce/xlam-function-calling-60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k), CC BY 4.0.

## Запуск в бесплатном Google Colab

1. В [Colab](https://colab.research.google.com/) откройте `colab.ipynb`. В блокноте есть весь исходный код. Подключитесь к Т4.
2. Выполните все ячейки. Для сохранения между отключениями можно включить `SAVE_TO_DRIVE` в первой ячейке и разрешить Colab подключить свой Google Drive. По умолчанию файлы находятся на временном диске Colab.
3. Последняя ячейка скачивает `hw03_results.zip`. Распакуйте его в корень проекта. Внутри будут итоговый `adapter/`, оба файла ответов, `experiments.csv` и заполненный `report.md`. При использовании Drive архив также сохраняется в папке `MyDrive/hw03_lora_tools`.

## Запуск из исходников в среде T4

Следующие команды выполняются в Colab или Linux-среде с CUDA. PyTorch используется из среды Colab, его фактическая версия записывается в статистику. Остальные версии закреплены по материалам курса.

```bash
python -m pip install -r requirements.txt
python hw03.py
python experiment.py
```

`experiment.py` запускает два базовых замера на dev и пять вариантов адаптера. Все варианты получают одну выборку из 2400 строк train. В 480 строках из списка удаляются все эталонные функции. На dev выбирается лучшая конечная конфигурация, у неё отдельно сравниваются промежуточные и конечные веса. При равной точности внутри этой пары выбирается более ранняя точка. Тестовые запросы используются только для генерации и проверки повторяемости.

Для повторения обучения итогового адаптера возьмите значения `config` и `checkpoint` из файла `adapter/training.json`, который входит в архив весов. Команда ниже читает выбранную конфигурацию автоматически. Веса будут в `runs/retrained/half` или `runs/retrained/full` согласно полю `checkpoint`.

```bash
python train.py --from-selection adapter/training.json --output runs/retrained
```

Для отдельного варианта и проверки на dev можно выполнить:

```bash
python train.py --config lora16_all --output runs/example
python predict.py --adapter runs/example/full --input data/dev.jsonl --output runs/dev_answers.jsonl
python score.py --pred runs/dev_answers.jsonl --ref data/dev.jsonl --errors runs/errors.jsonl
```

## Получение ответов

Скачайте архив адаптера по ссылке в начале README и распакуйте `adapter.zip` в корень проекта. В архиве уже есть каталог `adapter/` с весами и конфигурацией. Файл `hw03_inference.json` задаёт режим загрузки базы.

```bash
python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl
python predict.py --adapter adapter --input data/test_inputs.jsonl --output test_answers.jsonl
```

Выход содержит строку на каждый входной ID. Пустой список обозначает отказ от вызова. Для ответа, который не удалось разобрать в ожидаемом формате, сохраняется JSON-значение `null`. Генерация жадная, размер батча по умолчанию 4. Команда с `--shots 3` добавляет три фиксированных примера из train.
