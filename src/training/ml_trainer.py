"""
Универсальный пайплайн обучения, подбора гиперпараметров (GridSearchCV)
и инференса для классических и ансамблевых ML-моделей на всех 4 задачах.
"""

from dataclasses import dataclass
import logging
import time
from typing import Any, Dict, Tuple

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV
from sklearn.multiclass import OneVsRestClassifier
from sklearn.multioutput import MultiOutputClassifier

from config import ML_CFG, MLConfig
from src.data.cifar100_loader import TaskDataset
from src.evaluation.metrics import compute_task_metrics

logger = logging.getLogger("lab3_cifar100.ml_trainer")


@dataclass
class ModelRunResult:
    """Результат обучения и тестирования одной модели на конкретной задаче."""
    task_name: str
    model_name: str
    model_group: str  # 'Classical ML', 'Ensemble ML', 'CNN'
    accuracy: float
    secondary_metric_name: str
    secondary_metric_value: float
    best_params: Dict[str, Any]
    train_time_sec: float
    y_true: np.ndarray
    y_pred: np.ndarray
    num_params: int = 0
    history: Dict[str, list] = None


def _wrap_estimator_for_task(
    estimator: Any,
    param_grid: Dict[str, list],
    task_name: str,
) -> Tuple[Any, Dict[str, list], str]:
    """
    Адаптирует sklearn/xgboost классификатор и сетку гиперпараметров под тип задачи:
    - binary / multiclass_cat -> без обёртки
    - multiclass_onehot -> OneVsRestClassifier (для единой работы с one-hot матрицами)
    - multilabel -> MultiOutputClassifier (независимые бинарные классификаторы на каждую метку)
    """
    est = clone(estimator)
    if task_name in ("binary", "multiclass_cat"):
        return est, param_grid, "accuracy"

    if task_name == "multiclass_onehot":
        wrapped = OneVsRestClassifier(est)
        prefixed_grid = {f"estimator__{k}": v for k, v in param_grid.items()}
        return wrapped, prefixed_grid, "accuracy"

    if task_name == "multilabel":
        wrapped = MultiOutputClassifier(est)
        prefixed_grid = {f"estimator__{k}": v for k, v in param_grid.items()}
        return wrapped, prefixed_grid, "accuracy"

    raise ValueError(f"Неизвестный тип задачи: {task_name}")


def _predict_for_task(model: Any, X: np.ndarray, task_name: str) -> np.ndarray:
    """Выполняет предсказание в формате, соответствующем типу задачи."""
    if task_name == "multiclass_onehot":
        # Для OneVsRestClassifier выбираем класс с максимальной вероятностью/решающей функцией,
        # чтобы гарантировать строго валидный one-hot вектор.
        if hasattr(model, "predict_proba"):
            scores = model.predict_proba(X)
        elif hasattr(model, "decision_function"):
            scores = model.decision_function(X)
        else:
            return model.predict(X)
        pred_idx = np.argmax(scores, axis=1)
        one_hot = np.zeros_like(scores, dtype=np.int64)
        one_hot[np.arange(len(pred_idx)), pred_idx] = 1
        return one_hot

    return model.predict(X)


def train_and_evaluate_ml_models(
    task: TaskDataset,
    X_train_feat: np.ndarray,
    X_test_feat: np.ndarray,
    model_specs: Dict[str, Tuple[Any, Dict[str, list]]],
    model_group: str,
    cfg: MLConfig = ML_CFG,
) -> Dict[str, ModelRunResult]:
    """
    Обучает набор ML-моделей с подбором гиперпараметров (GridSearchCV) и оценивает на тесте.
    """
    results: Dict[str, ModelRunResult] = {}

    for model_name, (base_est, param_grid) in model_specs.items():
        logger.info("[%s] Обучение %s (%s)...", task.task_name, model_name, model_group)
        t0 = time.perf_counter()

        estimator, grid, scoring = _wrap_estimator_for_task(base_est, param_grid, task.task_name)
        search = GridSearchCV(
            estimator=estimator,
            param_grid=grid,
            scoring=scoring,
            cv=cfg.cv_folds,
            n_jobs=cfg.n_jobs,
            refit=True,
            error_score="raise",
        )
        search.fit(X_train_feat, task.y_train)
        best_model = search.best_estimator_
        y_pred = _predict_for_task(best_model, X_test_feat, task.task_name)
        elapsed = time.perf_counter() - t0

        metrics = compute_task_metrics(task.y_test, y_pred, task.task_name)
        logger.info(
            "[%s] %s -> Test Accuracy=%.4f (%s=%.4f), время=%.1f с, best_params=%s",
            task.task_name,
            model_name,
            metrics["accuracy"],
            metrics["secondary_name"],
            metrics["secondary_value"],
            elapsed,
            search.best_params_,
        )

        results[model_name] = ModelRunResult(
            task_name=task.task_name,
            model_name=model_name,
            model_group=model_group,
            accuracy=metrics["accuracy"],
            secondary_metric_name=metrics["secondary_name"],
            secondary_metric_value=metrics["secondary_value"],
            best_params=search.best_params_,
            train_time_sec=elapsed,
            y_true=task.y_test,
            y_pred=y_pred,
        )

    return results
