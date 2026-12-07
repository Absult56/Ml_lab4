# Лабораторная работа №3: Классификация изображений CIFAR-100. Свёрточные нейронные сети (Вариант 12)

Структурированный Python-проект для сравнения классических методов машинного обучения, ансамблевых алгоритмов и свёрточных нейронных сетей (PyTorch) на датасете **CIFAR-100**.

## Вариант 12 — Постановка задач

1. **Бинарная классификация (`binary`):**
   - Целевой суперкласс: `large omnivores and herbivores` (`camel`, `cattle`, `chimpanzee`, `elephant`, `kangaroo`) — метка `1`.
   - Все остальные классы CIFAR-100 — метка `0`.
2. **Многоклассовая классификация — категориальные метки (`multiclass_cat`):**
   - Классы: `elephant` (`0`), `chimpanzee` (`1`), `kangaroo` (`2`).
3. **Многоклассовая классификация — One-Hot кодирование (`multiclass_onehot`):**
   - Классы: `elephant` (`[1,0,0]`), `chimpanzee` (`[0,1,0]`), `kangaroo` (`[0,0,1]`).
4. **Многометочная классификация (`multilabel`):**
   - Одновременное определение комбинации «суперкласс + точный класс» для:
     - `whale` (`aquatic_mammals`)
     - `ray` (`fish`)
     - `cloud` (`large_natural_outdoor_scenes`)
     - `roses` / `rose` (`flowers`)
   - Целевой вектор длины 8 (4 бинарные метки суперклассов + 4 бинарные метки точных классов).

## Реализованные методы

1. **Одиночные методы ML** (с подбором гиперпараметров через `GridSearchCV`):
   - K-Nearest Neighbors (`KNN`)
   - Support Vector Machine (`SVM`)
   - Decision Tree (`DecisionTree`)
2. **Ансамблевые методы ML** (с подбором гиперпараметров через `GridSearchCV`):
   - Random Forest (`RandomForest`)
   - Bagging (`Bagging`)
   - Gradient Boosting (`XGBoost`, с автоматическим переключением на `HistGradientBoostingClassifier`, если `xgboost` не установлен)
3. **Свёрточные нейронные сети (PyTorch)**:
   - `CNN_SingleConv` — одиночный свёрточный слой + ReLU + полносвязные слои.
   - `CNN_MultiConv` — несколько свёрточных слоёв (`stride=2`, без pooling и нормализации) + FC.
   - `CNN_Full_Pool_BN` — свёрточные блоки с `BatchNorm2d`, `MaxPool2d` и `Dropout` + FC.

## Структура проекта

```text
lab3_cifar100_variant12/
├── main.py                        # Главная точка входа (CLI)
├── config.py                      # Конфигурация варианта 12, гиперпараметры и пути
├── requirements.txt               # Список зависимостей
├── README.md                      # Документация проекта
├── src/
│   ├── data/
│   │   ├── cifar100_loader.py     # Загрузка CIFAR-100 и формирование 4 задач варианта 12
│   │   └── preprocessing.py       # Признаки (RGB-гистограммы + StandardScaler + PCA) и PyTorch Dataset
│   ├── models/
│   │   ├── classical_ml.py        # KNN, SVM, Decision Tree + сетки гиперпараметров
│   │   ├── ensemble_ml.py         # Random Forest, Bagging, Gradient Boosting + сетки
│   │   └── cnn_models.py          # 3 архитектуры CNN на PyTorch + подсчёт параметров
│   ├── training/
│   │   ├── ml_trainer.py          # Обучение и кросс-валидация ML-моделей (в т.ч. OneVsRest / MultiOutput)
│   │   └── cnn_trainer.py         # Обучение PyTorch CNN, сохранение кривых обучения
│   ├── evaluation/
│   │   ├── metrics.py             # Расчёт Accuracy, F1, Hamming Accuracy, Confusion Matrix
│   │   ├── visualization.py       # Матрицы ошибок, кривые обучения, графики сравнения
│   │   └── report_generator.py    # Автогенерация summary_metrics.csv и report.md
│   └── utils/
│       └── seed.py                # Фиксация seed, выбор CPU/GPU, логирование
└── tests/
    └── test_pipeline.py           # Автономный smoke-тест всего пайплайна
```

## Установка и запуск

```bash
# 1. Создание и активация виртуального окружения (рекомендуется)
python -m venv .venv
source .venv/bin/activate      # Linux / macOS
# .venv\Scripts\activate     # Windows

# 2. Установка зависимостей
pip install -r requirements.txt

# 3. Полный запуск всех 4 задач и всех 9 методов (датасет CIFAR-100 скачается автоматически в data/)
python main.py

# Быстрый запуск (уменьшенная сетка гиперпараметров и 5 эпох CNN)
python main.py --quick

# Запуск только отдельных задач
python main.py --tasks binary multiclass_cat

# Проверка работоспособности без скачивания датасета (на синтетических данных)
python -m tests.test_pipeline
```

## Выходные артефакты (папка `results/`)

После выполнения `main.py` в папке `results/` автоматически формируются:
- `summary_metrics.csv` — сводная таблица метрик (`Test Accuracy`, вспомогательная метрика, число параметров CNN, лучшие гиперпараметры, время обучения).
- `report.md` — итоговый аналитический отчёт с определением наилучших и наихудших методов по каждой задаче и интерпретацией причин.
- `plots/<task_name>/confusion_matrices/` — графики матриц ошибок для всех 9 моделей (для `multilabel` также строятся пометочные 2x2 матрицы).
- `plots/<task_name>/accuracy_comparison.png` — сравнительная диаграмма точности всех методов.
- `plots/<task_name>/cnn_learning_curves.png` — кривые обучения (`Loss` и `Accuracy` по эпохам) для 3 архитектур CNN.
- `plots/<task_name>/cnn_parameters_comparison.png` — сравнение числа внутренних параметров CNN.
