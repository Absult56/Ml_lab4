"""
Одиночные методы машинного обучения (п. 1 задания):
  1.1. K-Nearest Neighbors (KNN)
  1.2. Support Vector Machine (SVM)
  1.3. Decision Tree (Дерево принятия решений)
Для каждого метода определены базовая модель и сетка гиперпараметров для GridSearchCV.
"""

from typing import Any, Dict, Tuple
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from config import RANDOM_SEED


def get_classical_model_specs(quick_mode: bool = False) -> Dict[str, Tuple[Any, Dict[str, list]]]:
    """
    Возвращает словарь: имя модели -> (экземпляр классификатора, сетка гиперпараметров).
    """
    if quick_mode:
        return {
            "KNN": (
                KNeighborsClassifier(),
                {"n_neighbors": [3, 7], "weights": ["distance"]},
            ),
            "SVM": (
                SVC(random_state=RANDOM_SEED),
                {"C": [1.0, 5.0], "kernel": ["rbf"]},
            ),
            "DecisionTree": (
                DecisionTreeClassifier(random_state=RANDOM_SEED),
                {"max_depth": [8, 16, None], "criterion": ["gini"]},
            ),
        }

    return {
        "KNN": (
            KNeighborsClassifier(),
            {
                "n_neighbors": [3, 5, 7, 11],
                "weights": ["uniform", "distance"],
                "metric": ["euclidean", "manhattan"],
            },
        ),
        "SVM": (
            SVC(probability=True, random_state=RANDOM_SEED),
            {
                "C": [0.5, 1.0, 5.0, 10.0],
                "kernel": ["rbf", "linear"],
                "gamma": ["scale", "auto"],
            },
        ),
        "DecisionTree": (
            DecisionTreeClassifier(random_state=RANDOM_SEED),
            {
                "max_depth": [6, 10, 15, 25, None],
                "min_samples_split": [2, 5, 10],
                "criterion": ["gini", "entropy"],
            },
        ),
    }
