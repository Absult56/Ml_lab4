# Отчёт по лабораторной работе №3 (Классификация. CNN. CIFAR-100) — Вариант 12

## 1. Постановка задач (Вариант 12)
- **Задача 1 (Бинарная классификация):** суперкласс `large omnivores and herbivores` против всех остальных.
- **Задача 2 (Многоклассовая, категориальные метки):** `elephant`, `chimpanzee`, `kangaroo`.
- **Задача 3 (Многоклассовая, One-Hot кодирование):** `elephant`, `chimpanzee`, `kangaroo`.
- **Задача 4 (Многометочная, суперкласс + точный класс):** `whale` (`aquatic mammals`), `ray` (`fish`), `cloud` (`large natural outdoor scenes`), `roses` (`flowers`).

## 2. Сводная таблица результатов (Test Accuracy)

| task              | model_group   | model_name                |   test_accuracy | secondary_metric   |   secondary_value |   num_params_cnn |   train_time_sec | best_params                                                                                      |
|:------------------|:--------------|:--------------------------|----------------:|:-------------------|------------------:|-----------------:|-----------------:|:-------------------------------------------------------------------------------------------------|
| binary            | Classical ML  | KNN                       |          0.6499 | F1-score           |            0.1634 |                  |             4.33 | {'n_neighbors': 7, 'weights': 'distance'}                                                        |
| binary            | Classical ML  | SVM                       |          0.6966 | F1-score           |            0.1965 |                  |             7.14 | {'C': 5.0, 'kernel': 'rbf'}                                                                      |
| binary            | Classical ML  | DecisionTree              |          0.4989 | F1-score           |            0.1389 |                  |             4.92 | {'criterion': 'gini', 'max_depth': 8}                                                            |
| binary            | Ensemble ML   | RandomForest              |          0.6191 | F1-score           |            0.1707 |                  |             5.83 | {'max_depth': 10, 'n_estimators': 100}                                                           |
| binary            | Ensemble ML   | Bagging                   |          0.6033 | F1-score           |            0.1615 |                  |            12.48 | {'max_samples': 0.8, 'n_estimators': 40}                                                         |
| binary            | Ensemble ML   | GradientBoosting (HistGB) |          0.6828 | F1-score           |            0.1892 |                  |             2.17 | {'learning_rate': 0.1, 'max_depth': 10, 'max_iter': 100}                                         |
| binary            | CNN           | CNN_SingleConv            |          0.7061 | F1-score           |            0.226  |           524993 |             6.53 | {'epochs': 20, 'lr': 0.001, 'batch_size': 64, 'optimizer': 'AdamW', 'loss': 'BCEWithLogitsLoss'} |
| binary            | CNN           | CNN_MultiConv             |          0.7624 | F1-score           |            0.2603 |           618049 |             6.96 | {'epochs': 20, 'lr': 0.001, 'batch_size': 64, 'optimizer': 'AdamW', 'loss': 'BCEWithLogitsLoss'} |
| binary            | CNN           | CNN_Full_Pool_BN          |          0.8251 | F1-score           |            0.326  |           665377 |            10.51 | {'epochs': 20, 'lr': 0.001, 'batch_size': 64, 'optimizer': 'AdamW', 'loss': 'BCEWithLogitsLoss'} |
| multiclass_cat    | Classical ML  | KNN                       |          0.6567 | Macro F1           |            0.6603 |                  |             0.58 | {'n_neighbors': 7, 'weights': 'distance'}                                                        |
| multiclass_cat    | Classical ML  | SVM                       |          0.75   | Macro F1           |            0.7492 |                  |             0.7  | {'C': 1.0, 'kernel': 'rbf'}                                                                      |
| multiclass_cat    | Classical ML  | DecisionTree              |          0.5867 | Macro F1           |            0.587  |                  |             0.71 | {'criterion': 'gini', 'max_depth': 8}                                                            |
| multiclass_cat    | Ensemble ML   | RandomForest              |          0.69   | Macro F1           |            0.6864 |                  |             1.29 | {'max_depth': 10, 'n_estimators': 100}                                                           |
| multiclass_cat    | Ensemble ML   | Bagging                   |          0.7033 | Macro F1           |            0.7012 |                  |             2.66 | {'max_samples': 0.8, 'n_estimators': 40}                                                         |
| multiclass_cat    | Ensemble ML   | GradientBoosting (HistGB) |          0.7067 | Macro F1           |            0.7045 |                  |             2.68 | {'learning_rate': 0.1, 'max_depth': 5, 'max_iter': 100}                                          |
| multiclass_cat    | CNN           | CNN_SingleConv            |          0.7733 | Macro F1           |            0.7725 |           525251 |             2.78 | {'epochs': 20, 'lr': 0.001, 'batch_size': 64, 'optimizer': 'AdamW', 'loss': 'CrossEntropyLoss'}  |
| multiclass_cat    | CNN           | CNN_MultiConv             |          0.8033 | Macro F1           |            0.8018 |           618563 |             2.48 | {'epochs': 20, 'lr': 0.001, 'batch_size': 64, 'optimizer': 'AdamW', 'loss': 'CrossEntropyLoss'}  |
| multiclass_cat    | CNN           | CNN_Full_Pool_BN          |          0.86   | Macro F1           |            0.8595 |           665891 |             3.16 | {'epochs': 20, 'lr': 0.001, 'batch_size': 64, 'optimizer': 'AdamW', 'loss': 'CrossEntropyLoss'}  |
| multiclass_onehot | Classical ML  | KNN                       |          0.6767 | Macro F1           |            0.6794 |                  |             0.16 | {'estimator__n_neighbors': 3, 'estimator__weights': 'distance'}                                  |
| multiclass_onehot | Classical ML  | SVM                       |          0.7633 | Macro F1           |            0.7629 |                  |             0.43 | {'estimator__C': 5.0, 'estimator__kernel': 'rbf'}                                                |
| multiclass_onehot | Classical ML  | DecisionTree              |          0.5433 | Macro F1           |            0.5466 |                  |             0.42 | {'estimator__criterion': 'gini', 'estimator__max_depth': 8}                                      |
| multiclass_onehot | Ensemble ML   | RandomForest              |          0.7067 | Macro F1           |            0.7007 |                  |             2    | {'estimator__max_depth': None, 'estimator__n_estimators': 50}                                    |
| multiclass_onehot | Ensemble ML   | Bagging                   |          0.7133 | Macro F1           |            0.7111 |                  |             8.23 | {'estimator__max_samples': 0.8, 'estimator__n_estimators': 40}                                   |
| multiclass_onehot | Ensemble ML   | GradientBoosting (HistGB) |          0.71   | Macro F1           |            0.7063 |                  |             3.04 | {'estimator__learning_rate': 0.1, 'estimator__max_depth': 5, 'estimator__max_iter': 100}         |
| multiclass_onehot | CNN           | CNN_SingleConv            |          0.7833 | Macro F1           |            0.7817 |           525251 |             2.79 | {'epochs': 20, 'lr': 0.001, 'batch_size': 64, 'optimizer': 'AdamW', 'loss': 'BCEWithLogitsLoss'} |
| multiclass_onehot | CNN           | CNN_MultiConv             |          0.7833 | Macro F1           |            0.782  |           618563 |             2.52 | {'epochs': 20, 'lr': 0.001, 'batch_size': 64, 'optimizer': 'AdamW', 'loss': 'BCEWithLogitsLoss'} |
| multiclass_onehot | CNN           | CNN_Full_Pool_BN          |          0.88   | Macro F1           |            0.8799 |           665891 |             3.26 | {'epochs': 20, 'lr': 0.001, 'batch_size': 64, 'optimizer': 'AdamW', 'loss': 'BCEWithLogitsLoss'} |
| multilabel        | Classical ML  | KNN                       |          0.6425 | Hamming Accuracy   |            0.8469 |                  |             0.35 | {'estimator__n_neighbors': 3, 'estimator__weights': 'distance'}                                  |
| multilabel        | Classical ML  | SVM                       |          0.715  | Hamming Accuracy   |            0.9019 |                  |             1.05 | {'estimator__C': 5.0, 'estimator__kernel': 'rbf'}                                                |
| multilabel        | Classical ML  | DecisionTree              |          0.4625 | Hamming Accuracy   |            0.8144 |                  |             1.34 | {'estimator__criterion': 'gini', 'estimator__max_depth': 8}                                      |
| multilabel        | Ensemble ML   | RandomForest              |          0.425  | Hamming Accuracy   |            0.8475 |                  |            10.56 | {'estimator__max_depth': None, 'estimator__n_estimators': 100}                                   |
| multilabel        | Ensemble ML   | Bagging                   |          0.595  | Hamming Accuracy   |            0.8744 |                  |            31.3  | {'estimator__max_samples': 0.8, 'estimator__n_estimators': 40}                                   |
| multilabel        | Ensemble ML   | GradientBoosting (HistGB) |          0.6575 | Hamming Accuracy   |            0.8938 |                  |            10.3  | {'estimator__learning_rate': 0.1, 'estimator__max_depth': 10, 'estimator__max_iter': 100}        |
| multilabel        | CNN           | CNN_SingleConv            |          0.7775 | Hamming Accuracy   |            0.9194 |           525896 |             3.69 | {'epochs': 20, 'lr': 0.001, 'batch_size': 64, 'optimizer': 'AdamW', 'loss': 'BCEWithLogitsLoss'} |
| multilabel        | CNN           | CNN_MultiConv             |          0.7925 | Hamming Accuracy   |            0.9122 |           619848 |             3.24 | {'epochs': 20, 'lr': 0.001, 'batch_size': 64, 'optimizer': 'AdamW', 'loss': 'BCEWithLogitsLoss'} |
| multilabel        | CNN           | CNN_Full_Pool_BN          |          0.8575 | Hamming Accuracy   |            0.9384 |           667176 |             4.3  | {'epochs': 20, 'lr': 0.001, 'batch_size': 64, 'optimizer': 'AdamW', 'loss': 'BCEWithLogitsLoss'} |

## 3. Сравнение числа внутренних параметров CNN

Пример для задачи `binary`:

| Архитектура CNN | Число обучаемых параметров | Test Accuracy |
|---|---:|---:|
| CNN_SingleConv | 524,993 | 0.7061 |
| CNN_MultiConv | 618,049 | 0.7624 |
| CNN_Full_Pool_BN | 665,377 | 0.8251 |

## 4. Наилучшие и наихудшие методы по каждой задаче и интерпретация

### 1. Бинарная классификация (large omnivores and herbivores vs others)
- **Наилучший метод:** `CNN_Full_Pool_BN` (CNN) — **Test Accuracy = 0.8251** (F1-score = 0.3260).
  *Интерпретация:* Полноценная CNN со слоями свёртки, MaxPooling, BatchNorm и Dropout извлекает иерархические пространственные признаки непосредственно из пикселей (32x32x3), устойчива к сдвигам и переобучению, поэтому закономерно показывает наивысшее качество.
- **Наихудший метод:** `DecisionTree` (Classical ML) — **Test Accuracy = 0.4989** (F1-score = 0.1389).
  *Интерпретация:* Одиночное дерево решений склонно к переобучению и строит разделения параллельно осям признаков, что плохо подходит для сложных визуальных паттернов цветных изображений.
- Графики матриц ошибок, сравнения точности и кривых обучения сохранены в `results/plots/binary/`.

### 2. Многоклассовая классификация (Категориальные метки: elephant, chimpanzee, kangaroo)
- **Наилучший метод:** `CNN_Full_Pool_BN` (CNN) — **Test Accuracy = 0.8600** (Macro F1 = 0.8595).
  *Интерпретация:* Полноценная CNN со слоями свёртки, MaxPooling, BatchNorm и Dropout извлекает иерархические пространственные признаки непосредственно из пикселей (32x32x3), устойчива к сдвигам и переобучению, поэтому закономерно показывает наивысшее качество.
- **Наихудший метод:** `DecisionTree` (Classical ML) — **Test Accuracy = 0.5867** (Macro F1 = 0.5870).
  *Интерпретация:* Одиночное дерево решений склонно к переобучению и строит разделения параллельно осям признаков, что плохо подходит для сложных визуальных паттернов цветных изображений.
- Графики матриц ошибок, сравнения точности и кривых обучения сохранены в `results/plots/multiclass_cat/`.

### 3. Многоклассовая классификация (One-Hot: elephant, chimpanzee, kangaroo)
- **Наилучший метод:** `CNN_Full_Pool_BN` (CNN) — **Test Accuracy = 0.8800** (Macro F1 = 0.8799).
  *Интерпретация:* Полноценная CNN со слоями свёртки, MaxPooling, BatchNorm и Dropout извлекает иерархические пространственные признаки непосредственно из пикселей (32x32x3), устойчива к сдвигам и переобучению, поэтому закономерно показывает наивысшее качество.
- **Наихудший метод:** `DecisionTree` (Classical ML) — **Test Accuracy = 0.5433** (Macro F1 = 0.5466).
  *Интерпретация:* Одиночное дерево решений склонно к переобучению и строит разделения параллельно осям признаков, что плохо подходит для сложных визуальных паттернов цветных изображений.
- Графики матриц ошибок, сравнения точности и кривых обучения сохранены в `results/plots/multiclass_onehot/`.

### 4. Многометочная классификация (суперкласс + точный класс: whale, ray, cloud, roses)
- **Наилучший метод:** `CNN_Full_Pool_BN` (CNN) — **Test Accuracy = 0.8575** (Hamming Accuracy = 0.9384).
  *Интерпретация:* Полноценная CNN со слоями свёртки, MaxPooling, BatchNorm и Dropout извлекает иерархические пространственные признаки непосредственно из пикселей (32x32x3), устойчива к сдвигам и переобучению, поэтому закономерно показывает наивысшее качество.
- **Наихудший метод:** `RandomForest` (Ensemble ML) — **Test Accuracy = 0.4250** (Hamming Accuracy = 0.8475).
  *Интерпретация:* Ансамбль деревьев снижает дисперсию (переобучение) одиночного дерева, но на изображениях всё равно ограничен качеством ручных/PCA признаков.
- Графики матриц ошибок, сравнения точности и кривых обучения сохранены в `results/plots/multilabel/`.
