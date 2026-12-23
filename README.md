# Мультиязычный классификатор обращений

Система автоматического определения языка и тематики клиентских обращений, написанная на чистом Python без тяжелых ML-фреймворков.

## Возможности
- **Определение языка и графики (5 классов):**
  - `ru` — русский
  - `uz-cyrl` — узбекский (кириллица)
  - `uz-latn` — узбекский (латиница, с нормализацией различных вариантов апострофов)
  - `kk-cyrl` — казахский (кириллица)
  - `kk-latn` — казахский (латиница)
- **Иерархическая классификация тем (20 конечных подтем в 8 корневых категориях):**
  - Собственная реализация многоклассового наивного байесовского классификатора (`NaiveBayes`) со сглаживанием Лапласа и вычислениями в логарифмическом пространстве (log-sum-exp).
  - Поддержка символьных n-грамм (`CharNgramExtractor`), словных n-грамм (`WordNgramExtractor`) и языкозависимых n-грамм с фильтрацией стоп-слов при сохранении отрицаний (`LanguageAwareNgramExtractor`).
- **Пороговая обработка неуверенных ответов:**
  - Если уверенность модели ниже заданного порога (`DEFAULT_TOPIC_THRESHOLD`), система возвращает общий родительский узел дерева тем с пометкой `(подтема не уточнена)` вместо ложного срабатывания.

---

## Структура проекта

```text
├── core/                   # Ядро библиотеки
│   ├── classifier.py       # Наивный байесовский классификатор и Prediction
│   ├── config.py           # Единая конфигурация путей и гиперпараметров
│   ├── dataset.py          # Загрузка, валидация, дедупликация и стратификация CSV
│   ├── decorators.py       # Декоратор @timed (логирование времени выполнения)
│   ├── exceptions.py       # Иерархия доменных исключений (ClassifierError)
│   ├── features.py         # Нормализация текста и экстракторы признаков
│   ├── language.py         # Детектор языка (LanguageDetector)
│   ├── model_storage.py    # Сохранение и загрузка моделей (pickle + проверка типов)
│   ├── pipeline.py         # Сквозной пайплайн (язык -> тема)
│   ├── resolution.py       # Пороговая логика и откат к общему префиксу темы
│   ├── taxonomy.py         # Дерево тем (паттерн Composite)
│   └── topic.py            # Тематический классификатор (TopicClassifier)
├── evaluation/             # Оценка качества и визуализация
│   ├── confusion_matrix.py # Построение матрицы ошибок
│   ├── evaluation.py       # Оценка пайплайна (ModelEvaluator)
│   ├── metrics.py          # Accuracy, Precision, Recall, F1, Macro F1
│   └── visualization.py    # Отрисовка матриц ошибок (matplotlib)
├── scripts/                # Утилиты обучения, валидации и диагностики
│   ├── analyze_dataset.py  # Статистика по классам и языкам
│   ├── analyze_errors.py   # Топ путаниц и разбор ошибок между парами тем
│   ├── compare_topic_features.py # Сравнение экстракторов признаков
│   ├── demo.py             # Демонстрация работы на примерах
│   ├── evaluate_fixed.py   # Оценка сохранённых моделей на test_fixed.csv
│   ├── prepare_data.py     # Формирование train.csv без утечки данных из test_fixed.csv
│   ├── train_models.py     # Обучение и сохранение моделей в models/
│   ├── tune_alpha.py       # Подбор коэффициента сглаживания alpha на валидации
│   ├── tune_threshold.py   # Подбор порога уверенности на валидации
│   └── visualize_evaluation.py # Генерация графиков confusion_top.png и confusion_leaves.png
├── tests/                  # Модульные и интеграционные тесты (pytest)
├── data/                   # Датасеты (dataset.csv, train.csv, test_fixed.csv)
├── models/                 # Сериализованные модели (language.pkl, topic.pkl)
├── reports/                # Визуальные отчёты
└── main.py                 # Интерактивный CLI-интерфейс
```

---

## Установка и подготовка

1. Создайте и активируйте виртуальное окружение (Python 3.12+):
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # Linux / macOS:
   source .venv/bin/activate
   ```

2. Установите зависимости:
   ```bash
   pip install -r requirements.txt
   ```

---

## Основные команды

Запуск всех команд выполняется из корневой директории проекта:

| Задача | Команда |
| :--- | :--- |
| **Запуск автотестов** | `py -m pytest -v` |
| **Подготовка выборки `train.csv` (без пересечений с тестом)** | `py -m scripts.prepare_data` |
| **Обучение моделей на `train.csv`** | `py -m scripts.train_models` |
| **Обучение финальных моделей на полном `dataset.csv`** | `py -m scripts.train_models --full` |
| **Оценка качества на отложенном тесте (`test_fixed.csv`)** | `py -m scripts.evaluate_fixed` |
| **Запуск интерактивного классификатора (CLI)** | `py main.py` |
| **Подбор гиперпараметра `alpha`** | `py -m scripts.tune_alpha` |
| **Подбор порога уверенности** | `py -m scripts.tune_threshold` |
| **Анализ ошибок классификации** | `py -m scripts.analyze_errors` |
| **Построение матриц ошибок в `reports/`** | `py -m scripts.visualize_evaluation` |

---

## Архитектурные решения и особенности реализации

- **Паттерны проектирования:**
  - **Strategy** (`core/features.py`, `core/classifier.py`) — взаимозаменяемые алгоритмы извлечения признаков (`WordExtractor`, `WordNgramExtractor`, `CharNgramExtractor`).
  - **Template Method** (`FeatureExtractor.__call__`) — единая валидация и Юникод-нормализация текста перед вызовом `extract()` в наследниках.
  - **Composite** (`core/taxonomy.py`) — древовидная иерархия тем (`TopicNode` -> `InnerNode`, `LeafNode`) с рекурсивным обходом `walk()`.
  - **Pipeline / Facade** (`core/pipeline.py`) — объединение детектора языка и тематического классификатора в единый интерфейс `ClassificationPipeline`.
- **Иерархия классов и исключений:**
  - Собственная иерархия исключений от `ClassifierError` (`core/exceptions.py`), наследование моделей (`LanguageDetector(NaiveBayes)`), перегрузка операторов контейнеров (`__len__`, `__iter__`, `__getitem__`, `__add__`, `__contains__` в `Dataset`, `Taxonomy`, `NaiveBayes`).
- **Современный Python 3.12+:**
  - Generic-синтаксис `def timed[**P, R]` и `type ... = ...` (PEP 695), `match/case`, `StrEnum`, `@override` (PEP 698), `typing.Self`, `frozen` + `slots` датаклассы, моржовый оператор `:=`.
