"""
Ансамблевые методы машинного обучения (п. 2 задания):
  2.1. Random Forest (Случайный лес)
  2.2. Bagging (Бэггинг)
  2.3. Gradient Boosting (Градиентный бустинг: XGBoost или HistGradientBoostingClassifier)
"""

import logging
from typing import Any, Dict, Tuple
from sklearn.ensemble import (
    BaggingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.tree import DecisionTreeClassifier

from config import RANDOM_SEED

logger = logging.getLogger("lab3_cifar100.models")

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False


def get_ensemble_model_specs(quick_mode: bool = False) -> Dict[str, Tuple[Any, Dict[str, list]]]:
    """
    Возвращает словарь: имя ансамблевой модели -> (классификатор, сетка гиперпараметров).
    """
    if HAS_XGBOOST:
        if quick_mode:
            gb_spec = (
                XGBClassifier(
                    random_state=RANDOM_SEED,
                    eval_metric="logloss",
                    n_jobs=1,
                    tree_method="hist",
                ),
                {"n_estimators": [50, 100], "max_depth": [4, 6], "learning_rate": [0.1]},
            )
        else:
            gb_spec = (
                XGBClassifier(
                    random_state=RANDOM_SEED,
                    eval_metric="logloss",
                    n_jobs=1,
                    tree_method="hist",
                ),
                {
                    "n_estimators": [100, 200],
                    "max_depth": [4, 6, 8],
                    "learning_rate": [0.05, 0.1, 0.2],
                },
            )
        gb_name = "GradientBoosting (XGBoost)"
    else:
        logger.info("XGBoost не установлен; для градиентного бустинга используется HistGradientBoostingClassifier.")
        if quick_mode:
            gb_spec = (
                HistGradientBoostingClassifier(random_state=RANDOM_SEED),
                {"max_iter": [50, 100], "max_depth": [5, 10], "learning_rate": [0.1]},
            )
        else:
            gb_spec = (
                HistGradientBoostingClassifier(random_state=RANDOM_SEED),
                {
                    "max_iter": [100, 200],
                    "max_depth": [5, 10, None],
                    "learning_rate": [0.05, 0.1, 0.2],
                },
            )
        gb_name = "GradientBoosting (HistGB)"

    if quick_mode:
        return {
            "RandomForest": (
                RandomForestClassifier(random_state=RANDOM_SEED),
                {"n_estimators": [50, 100], "max_depth": [10, None]},
            ),
            "Bagging": (
                BaggingClassifier(
                    estimator=DecisionTreeClassifier(max_depth=12, random_state=RANDOM_SEED),
                    random_state=RANDOM_SEED,
                ),
                {"n_estimators": [20, 40], "max_samples": [0.8, 1.0]},
            ),
            gb_name: gb_spec,
        }

    return {
        "RandomForest": (
            RandomForestClassifier(random_state=RANDOM_SEED),
            {
                "n_estimators": [100, 200, 300],
                "max_depth": [10, 20, None],
                "min_samples_split": [2, 5],
            },
        ),
        "Bagging": (
            BaggingClassifier(
                estimator=DecisionTreeClassifier(max_depth=15, random_state=RANDOM_SEED),
                random_state=RANDOM_SEED,
            ),
            {
                "n_estimators": [30, 50, 100],
                "max_samples": [0.7, 0.9, 1.0],
                "max_features": [0.7, 1.0],
            },
        ),
        gb_name: gb_spec,
    }
