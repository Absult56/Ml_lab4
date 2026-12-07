"""
Модуль обучения и оценки свёрточных нейронных сетей (PyTorch)
для всех 4 задач классификации с логированием кривых обучения (loss и accuracy).
"""

import copy
import logging
import time
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

from config import CNN_CFG, RANDOM_SEED, CNNConfig
from src.data.cifar100_loader import TaskDataset
from src.data.preprocessing import CIFAR100TorchDataset
from src.evaluation.metrics import compute_task_metrics
from src.models.cnn_models import build_cnn_models, count_parameters
from src.training.ml_trainer import ModelRunResult

logger = logging.getLogger("lab3_cifar100.cnn_trainer")


def _get_out_dim_and_criterion(task: TaskDataset) -> Tuple[int, nn.Module]:
    if task.task_name == "binary":
        return 1, nn.BCEWithLogitsLoss()
    if task.task_name == "multiclass_cat":
        return len(task.class_names), nn.CrossEntropyLoss()
    if task.task_name == "multiclass_onehot":
        # При one-hot кодировании используем BCEWithLogitsLoss по каждому классу
        return task.y_train.shape[1], nn.BCEWithLogitsLoss()
    if task.task_name == "multilabel":
        return task.y_train.shape[1], nn.BCEWithLogitsLoss()
    raise ValueError(f"Неизвестный тип задачи: {task.task_name}")


def _logits_to_predictions(logits: torch.Tensor, task_name: str) -> np.ndarray:
    with torch.no_grad():
        if task_name == "binary":
            probs = torch.sigmoid(logits.squeeze(-1))
            return (probs >= 0.5).long().cpu().numpy()
        if task_name == "multiclass_cat":
            return torch.argmax(logits, dim=1).long().cpu().numpy()
        if task_name == "multiclass_onehot":
            idx = torch.argmax(logits, dim=1).cpu().numpy()
            out = np.zeros((len(idx), logits.shape[1]), dtype=np.int64)
            out[np.arange(len(idx)), idx] = 1
            return out
        if task_name == "multilabel":
            probs = torch.sigmoid(logits)
            return (probs >= 0.5).long().cpu().numpy()
    raise ValueError(f"Неизвестный тип задачи: {task_name}")


def _evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    task_name: str,
    device: torch.device,
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_true, all_pred = [], []

    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            if task_name == "binary":
                loss = criterion(logits.squeeze(-1), yb)
            else:
                loss = criterion(logits, yb)
            batch_size = xb.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

            preds = _logits_to_predictions(logits, task_name)
            all_pred.append(preds)
            all_true.append(yb.long().cpu().numpy())

    y_true = np.concatenate(all_true, axis=0)
    y_pred = np.concatenate(all_pred, axis=0)
    metrics = compute_task_metrics(y_true, y_pred, task_name)
    return total_loss / max(total_samples, 1), metrics["accuracy"], y_true, y_pred


def _train_single_cnn(
    model: nn.Module,
    task: TaskDataset,
    cfg: CNNConfig,
    device: torch.device,
) -> Tuple[ModelRunResult, nn.Module]:
    out_dim, criterion = _get_out_dim_and_criterion(task)
    model = model.to(device)

    # Стратифицированное разбиение train на train/val
    stratify_labels = None
    if task.task_name in ("binary", "multiclass_cat"):
        stratify_labels = task.y_train
    elif task.task_name == "multiclass_onehot":
        stratify_labels = np.argmax(task.y_train, axis=1)

    X_tr, X_val, y_tr, y_val = train_test_split(
        task.X_train,
        task.y_train,
        test_size=cfg.val_split,
        random_state=RANDOM_SEED,
        stratify=stratify_labels,
    )

    train_ds = CIFAR100TorchDataset(X_tr, y_tr, task_name=task.task_name, augment=True)
    val_ds = CIFAR100TorchDataset(X_val, y_val, task_name=task.task_name, augment=False)
    test_ds = CIFAR100TorchDataset(task.X_test, task.y_test, task_name=task.task_name, augment=False)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg.epochs, 1))

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = -1.0
    best_weights = copy.deepcopy(model.state_dict())

    t0 = time.perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running_loss = 0.0
        total_samples = 0
        tr_true, tr_pred = [], []

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            if task.task_name == "binary":
                loss = criterion(logits.squeeze(-1), yb)
            else:
                loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            bs = xb.size(0)
            running_loss += loss.item() * bs
            total_samples += bs
            tr_pred.append(_logits_to_predictions(logits, task.task_name))
            tr_true.append(yb.long().cpu().numpy())

        scheduler.step()

        train_loss = running_loss / max(total_samples, 1)
        train_acc = compute_task_metrics(
            np.concatenate(tr_true, axis=0),
            np.concatenate(tr_pred, axis=0),
            task.task_name,
        )["accuracy"]
        val_loss, val_acc, _, _ = _evaluate_loader(model, val_loader, criterion, task.task_name, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_weights = copy.deepcopy(model.state_dict())

    elapsed = time.perf_counter() - t0
    model.load_state_dict(best_weights)
    _, _, y_true, y_pred = _evaluate_loader(model, test_loader, criterion, task.task_name, device)
    metrics = compute_task_metrics(y_true, y_pred, task.task_name)

    res = ModelRunResult(
        task_name=task.task_name,
        model_name="",
        model_group="CNN",
        accuracy=metrics["accuracy"],
        secondary_metric_name=metrics["secondary_name"],
        secondary_metric_value=metrics["secondary_value"],
        best_params={
            "epochs": cfg.epochs,
            "lr": cfg.learning_rate,
            "batch_size": cfg.batch_size,
            "optimizer": "AdamW",
            "loss": criterion.__class__.__name__,
        },
        train_time_sec=elapsed,
        y_true=y_true,
        y_pred=y_pred,
        num_params=count_parameters(model),
        history=history,
    )
    return res, model


def train_and_evaluate_cnn_models(
    task: TaskDataset,
    cfg: CNNConfig = CNN_CFG,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, ModelRunResult]:
    """Обучает и оценивает все 3 архитектуры CNN для выбранной задачи."""
    out_dim, _ = _get_out_dim_and_criterion(task)
    models = build_cnn_models(out_dim=out_dim)
    results: Dict[str, ModelRunResult] = {}

    for model_name, model in models.items():
        n_params = count_parameters(model)
        logger.info("[%s] Обучение %s (параметров: %d, устройство: %s)...", task.task_name, model_name, n_params, device)
        res, _ = _train_single_cnn(model, task, cfg, device)
        res.model_name = model_name
        logger.info(
            "[%s] %s -> Test Accuracy=%.4f (%s=%.4f), параметров=%d, время=%.1f с",
            task.task_name,
            model_name,
            res.accuracy,
            res.secondary_metric_name,
            res.secondary_metric_value,
            res.num_params,
            res.train_time_sec,
        )
        results[model_name] = res

    return results
