"""
Модуль визуализации результатов (п. 3 и п. 4 задания):
  - Матрицы ошибок (Confusion Matrix) для всех моделей и всех задач;
  - Пометочные 2x2 матрицы ошибок для многометочной задачи;
  - Кривые обучения CNN (Loss и Accuracy по эпохам);
  - Сравнение точности (Accuracy) всех методов;
  - Сравнение числа внутренних параметров архитектур CNN.
"""

from pathlib import Path
from typing import Dict, List
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from src.data.cifar100_loader import TaskDataset
from src.evaluation.metrics import (
    build_confusion_matrix_for_task,
    build_per_label_confusion_matrices,
)
from src.training.ml_trainer import ModelRunResult

sns.set_theme(style="whitegrid")


def _safe_filename(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", name).strip("_").lower()


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    title: str,
    save_path: Path,
) -> None:
    """Сохраняет тепловую карту матрицы ошибок."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig_size = max(5.5, 1.2 * len(class_names) + 2.5)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.85))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
        ax=ax,
    )
    ax.set_xlabel("Prediction", fontsize=11)
    ax.set_ylabel("Actual", fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold")
    plt.xticks(rotation=25, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_multilabel_per_label_cms(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_names: List[str],
    title: str,
    save_path: Path,
) -> None:
    """Сохраняет сетку бинарных матриц ошибок (2x2) для каждой метки в multilabel-задаче."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    cms = build_per_label_confusion_matrices(y_true, y_pred)
    n_labels = len(label_names)
    cols = 4
    rows = int(np.ceil(n_labels / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.5 * rows))
    axes = np.array(axes).reshape(-1)

    for idx in range(len(axes)):
        ax = axes[idx]
        if idx < n_labels:
            sns.heatmap(
                cms[idx],
                annot=True,
                fmt="d",
                cmap="Blues",
                xticklabels=["0", "1"],
                yticklabels=["0", "1"],
                cbar=False,
                ax=ax,
            )
            ax.set_title(label_names[idx], fontsize=10, fontweight="bold")
            ax.set_xlabel("Pred")
            ax.set_ylabel("Actual")
        else:
            ax.axis("off")

    fig.suptitle(title, fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_cnn_learning_curves(
    cnn_results: Dict[str, ModelRunResult],
    task_title: str,
    save_path: Path,
) -> None:
    """Строит графики кривых обучения (Loss и Accuracy по эпохам) для всех 3 CNN."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for model_name, res in cnn_results.items():
        if not res.history:
            continue
        epochs = range(1, len(res.history["train_loss"]) + 1)
        axes[0].plot(epochs, res.history["train_loss"], linestyle="--", alpha=0.7, label=f"{model_name} (train)")
        axes[0].plot(epochs, res.history["val_loss"], linewidth=2.0, label=f"{model_name} (val)")

        axes[1].plot(epochs, res.history["train_acc"], linestyle="--", alpha=0.7, label=f"{model_name} (train)")
        axes[1].plot(epochs, res.history["val_acc"], linewidth=2.0, label=f"{model_name} (val)")

    axes[0].set_title("Функция потерь (Loss) по эпохам", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Эпоха")
    axes[0].set_ylabel("Loss")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.4)

    axes[1].set_title("Точность (Accuracy) по эпохам", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Эпоха")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.4)

    fig.suptitle(f"Кривые обучения CNN — {task_title}", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_accuracy_comparison(
    all_results: Dict[str, ModelRunResult],
    task_title: str,
    save_path: Path,
) -> None:
    """Столбчатая диаграмма сравнения Test Accuracy всех моделей на задаче."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    sorted_items = sorted(all_results.items(), key=lambda kv: kv[1].accuracy, reverse=True)
    names = [k for k, _ in sorted_items]
    accs = [v.accuracy for _, v in sorted_items]
    groups = [v.model_group for _, v in sorted_items]

    palette = {"Classical ML": "#4C72B0", "Ensemble ML": "#55A868", "CNN": "#C44E52"}
    colors = [palette.get(g, "#8172B2") for g in groups]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    bars = ax.barh(names[::-1], accs[::-1], color=colors[::-1], edgecolor="black", alpha=0.9)
    for bar, val in zip(bars, accs[::-1]):
        ax.text(val + 0.01, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", fontsize=9)

    ax.set_xlim(0, min(1.12, max(accs) + 0.15 if accs else 1.0))
    ax.set_xlabel("Test Accuracy", fontsize=11)
    ax.set_title(f"Сравнение точности методов — {task_title}", fontsize=12, fontweight="bold")

    # Легенда по группам методов
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=color, label=group)
        for group, color in palette.items()
    ]
    ax.legend(handles=handles, loc="lower right")
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_cnn_parameters_comparison(
    cnn_results: Dict[str, ModelRunResult],
    save_path: Path,
) -> None:
    """Сравнительная диаграмма числа обучаемых параметров архитектур CNN."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    names = list(cnn_results.keys())
    params = [res.num_params for res in cnn_results.values()]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(names, params, color=["#4C72B0", "#DD8452", "#C44E52"], edgecolor="black")
    for bar, val in zip(bars, params):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val,
            f"{val:,}".replace(",", " "),
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_ylabel("Число внутренних обучаемых параметров")
    ax.set_title("Сравнение числа параметров свёрточных нейронных сетей", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def generate_task_plots(
    task: TaskDataset,
    results: Dict[str, ModelRunResult],
    plots_root: Path,
) -> None:
    """Генерирует весь комплект графиков для одной задачи."""
    task_dir = plots_root / task.task_name
    cm_dir = task_dir / "confusion_matrices"
    cm_dir.mkdir(parents=True, exist_ok=True)

    # 1. Матрицы ошибок для каждой модели
    for model_name, res in results.items():
        cm, labels = build_confusion_matrix_for_task(
            res.y_true, res.y_pred, task.task_name, task.class_names, task.combo_names
        )
        plot_confusion_matrix(
            cm=cm,
            class_names=labels,
            title=f"Confusion Matrix: {model_name} ({task.task_name})",
            save_path=cm_dir / f"cm_{_safe_filename(model_name)}.png",
        )
        if task.task_name == "multilabel":
            plot_multilabel_per_label_cms(
                y_true=res.y_true,
                y_pred=res.y_pred,
                label_names=task.class_names,
                title=f"Per-Label Confusion Matrices: {model_name}",
                save_path=cm_dir / f"cm_per_label_{_safe_filename(model_name)}.png",
            )

    # 2. Сравнение Accuracy всех методов
    plot_accuracy_comparison(
        all_results=results,
        task_title=task.task_title,
        save_path=task_dir / "accuracy_comparison.png",
    )

    # 3. Кривые обучения CNN и сравнение числа параметров
    cnn_only = {k: v for k, v in results.items() if v.model_group == "CNN"}
    if cnn_only:
        plot_cnn_learning_curves(
            cnn_results=cnn_only,
            task_title=task.task_title,
            save_path=task_dir / "cnn_learning_curves.png",
        )
        plot_cnn_parameters_comparison(
            cnn_results=cnn_only,
            save_path=task_dir / "cnn_parameters_comparison.png",
        )
