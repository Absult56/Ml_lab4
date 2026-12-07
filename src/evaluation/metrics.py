"""
Модуль расчёта метрик качества классификации и матриц ошибок для всех 4 задач.
"""

from typing import Dict, List, Tuple
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    hamming_loss,
    multilabel_confusion_matrix,
)


def compute_task_metrics(y_true: np.ndarray, y_pred: np.ndarray, task_name: str) -> Dict:
    """
    Вычисляет основную метрику (Test Accuracy) и вспомогательную метрику для задачи.
    """
    if task_name == "binary":
        acc = float(accuracy_score(y_true, y_pred))
        f1 = float(f1_score(y_true, y_pred, zero_division=0))
        return {
            "accuracy": acc,
            "secondary_name": "F1-score",
            "secondary_value": f1,
        }

    if task_name == "multiclass_cat":
        acc = float(accuracy_score(y_true, y_pred))
        f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        return {
            "accuracy": acc,
            "secondary_name": "Macro F1",
            "secondary_value": f1,
        }

    if task_name == "multiclass_onehot":
        y_true_idx = np.argmax(y_true, axis=1)
        y_pred_idx = np.argmax(y_pred, axis=1)
        acc = float(accuracy_score(y_true_idx, y_pred_idx))
        f1 = float(f1_score(y_true_idx, y_pred_idx, average="macro", zero_division=0))
        return {
            "accuracy": acc,
            "secondary_name": "Macro F1",
            "secondary_value": f1,
        }

    if task_name == "multilabel":
        # Subset Accuracy (Exact Match): все 8 бинарных меток (суперкласс + точный класс) совпали
        subset_acc = float(accuracy_score(y_true, y_pred))
        hamming_acc = float(1.0 - hamming_loss(y_true, y_pred))
        return {
            "accuracy": subset_acc,
            "secondary_name": "Hamming Accuracy",
            "secondary_value": hamming_acc,
        }

    raise ValueError(f"Неизвестный тип задачи: {task_name}")


def build_confusion_matrix_for_task(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    task_name: str,
    class_names: List[str],
    combo_names: List[str] = None,
) -> Tuple[np.ndarray, List[str]]:
    """
    Строит матрицу ошибок и подписи осей для задачи.
    Для multilabel строит матрицу ошибок по комбинациям «суперкласс + точный класс»
    (невалидные/частичные комбинации относятся в столбец 'Invalid/Other').
    """
    if task_name in ("binary", "multiclass_cat"):
        labels = list(range(len(class_names)))
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        return cm, class_names

    if task_name == "multiclass_onehot":
        y_t = np.argmax(y_true, axis=1)
        y_p = np.argmax(y_pred, axis=1)
        labels = list(range(len(class_names)))
        cm = confusion_matrix(y_t, y_p, labels=labels)
        return cm, class_names

    if task_name == "multilabel":
        # Находим уникальные истинные бинарные векторы-комбинации (суперкласс + точный класс)
        # Порядок: для каждого i-го точного класса (4..7) активны биты (i, 4+i)
        n_combos = y_true.shape[1] // 2
        valid_patterns = []
        for i in range(n_combos):
            vec = np.zeros(y_true.shape[1], dtype=np.int64)
            vec[i] = 1
            vec[n_combos + i] = 1
            valid_patterns.append(tuple(vec.tolist()))

        pattern_to_id = {pat: idx for idx, pat in enumerate(valid_patterns)}
        other_id = n_combos

        y_t_combo = np.array([pattern_to_id.get(tuple(row.tolist()), other_id) for row in y_true])
        y_p_combo = np.array([pattern_to_id.get(tuple(row.tolist()), other_id) for row in y_pred])

        has_other = np.any(y_p_combo == other_id) or np.any(y_t_combo == other_id)
        names = list(combo_names) if combo_names else [f"Combo {i}" for i in range(n_combos)]
        if has_other:
            labels = list(range(n_combos + 1))
            names = names + ["Invalid/Other"]
        else:
            labels = list(range(n_combos))
        cm = confusion_matrix(y_t_combo, y_p_combo, labels=labels)
        return cm, names

    raise ValueError(f"Неизвестный тип задачи: {task_name}")


def build_per_label_confusion_matrices(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Возвращает массив (n_labels, 2, 2) бинарных матриц ошибок для многометочной задачи."""
    return multilabel_confusion_matrix(y_true, y_pred)
