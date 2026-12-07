"""
Главная точка входа для запуска лабораторной работы №3 (CIFAR-100, Вариант 12).

Примеры запуска:
    python main.py                        # Полный прогон всех 4 задач и всех 9 методов
    python main.py --quick                # Быстрый прогон (уменьшенная сетка гиперпараметров и 5 эпох CNN)
    python main.py --tasks binary multilabel
    python main.py --synthetic-test       # Автономный прогон на синтетических данных (без интернета)
"""

import argparse
from dataclasses import replace
from pathlib import Path
from typing import Dict, List

from config import (
    CNN_CFG,
    DATA_DIR,
    ML_CFG,
    PLOTS_DIR,
    PREPROCESSING_CFG,
    RANDOM_SEED,
    RESULTS_DIR,
)
from src.data.cifar100_loader import (
    TaskDataset,
    build_all_tasks,
    generate_synthetic_cifar100,
    load_cifar100_raw,
)
from src.data.preprocessing import ImageFeatureExtractor
from src.evaluation.report_generator import save_results_and_report
from src.evaluation.visualization import generate_task_plots
from src.models.classical_ml import get_classical_model_specs
from src.models.ensemble_ml import get_ensemble_model_specs
from src.training.cnn_trainer import train_and_evaluate_cnn_models
from src.training.ml_trainer import ModelRunResult, train_and_evaluate_ml_models
from src.utils.seed import get_device, set_seed, setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Лабораторная работа №3: Классификация изображений CIFAR-100 (Вариант 12)"
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["binary", "multiclass_cat", "multiclass_onehot", "multilabel"],
        choices=["binary", "multiclass_cat", "multiclass_onehot", "multilabel"],
        help="Список задач для выполнения (по умолчанию все 4 задачи).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Быстрый режим (уменьшенная сетка гиперпараметров и меньше эпох CNN).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Переопределить число эпох обучения CNN.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
        help="Устройство вычислений для PyTorch CNN.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(RESULTS_DIR),
        help="Директория для сохранения таблиц, графиков и отчёта.",
    )
    parser.add_argument(
        "--synthetic-test",
        action="store_true",
        help="Запуск на синтетическом мини-датасете CIFAR-100 (для проверки без интернета).",
    )
    return parser.parse_args()


def run_pipeline(
    selected_tasks: List[str],
    quick: bool = False,
    epochs_override: int = None,
    device_str: str = "auto",
    output_dir: Path = RESULTS_DIR,
    synthetic_test: bool = False,
) -> Path:
    logger = setup_logging()
    set_seed(RANDOM_SEED)
    device = get_device(device_str)

    logger.info("=== Старт лабораторной работы №3 (CIFAR-100, Вариант 12) ===")
    logger.info("Устройство для CNN: %s | Режим quick=%s | Synthetic=%s", device, quick, synthetic_test)

    if synthetic_test:
        raw = generate_synthetic_cifar100(samples_per_class_train=24, samples_per_class_test=8)
    else:
        raw = load_cifar100_raw(DATA_DIR)

    all_tasks: Dict[str, TaskDataset] = build_all_tasks(raw)
    tasks_to_run = {k: all_tasks[k] for k in selected_tasks}

    ml_cfg = replace(ML_CFG, quick_mode=quick, cv_folds=2 if quick else ML_CFG.cv_folds)
    cnn_epochs = epochs_override if epochs_override is not None else (5 if quick else CNN_CFG.epochs)
    cnn_cfg = replace(CNN_CFG, epochs=cnn_epochs, device=device_str)
    prep_cfg = replace(PREPROCESSING_CFG, pca_components=32 if synthetic_test else PREPROCESSING_CFG.pca_components)

    classical_specs = get_classical_model_specs(quick_mode=quick)
    ensemble_specs = get_ensemble_model_specs(quick_mode=quick)

    plots_dir = Path(output_dir) / "plots"
    all_task_results: Dict[str, Dict[str, ModelRunResult]] = {}

    for task_name, task in tasks_to_run.items():
        logger.info("------------------------------------------------------------")
        logger.info("ЗАДАЧА: %s", task.task_title)
        logger.info("------------------------------------------------------------")

        # 1. Предварительная обработка признаков для классических и ансамблевых ML-методов
        extractor = ImageFeatureExtractor(cfg=prep_cfg)
        X_train_feat = extractor.fit_transform(task.X_train)
        X_test_feat = extractor.transform(task.X_test)
        logger.info("[%s] Извлечены признаки для ML: train=%s, test=%s", task_name, X_train_feat.shape, X_test_feat.shape)

        task_results: Dict[str, ModelRunResult] = {}

        # 2. Одиночные методы ML (KNN, SVM, Decision Tree)
        task_results.update(
            train_and_evaluate_ml_models(
                task=task,
                X_train_feat=X_train_feat,
                X_test_feat=X_test_feat,
                model_specs=classical_specs,
                model_group="Classical ML",
                cfg=ml_cfg,
            )
        )

        # 3. Ансамблевые методы ML (Random Forest, Bagging, Gradient Boosting)
        task_results.update(
            train_and_evaluate_ml_models(
                task=task,
                X_train_feat=X_train_feat,
                X_test_feat=X_test_feat,
                model_specs=ensemble_specs,
                model_group="Ensemble ML",
                cfg=ml_cfg,
            )
        )

        # 4. Свёрточные нейронные сети (SingleConv, MultiConv, FullCNN)
        task_results.update(
            train_and_evaluate_cnn_models(
                task=task,
                cfg=cnn_cfg,
                device=device,
            )
        )

        all_task_results[task_name] = task_results

        # 5. Визуализация результатов для текущей задачи
        generate_task_plots(task=task, results=task_results, plots_root=plots_dir)
        logger.info("[%s] Графики сохранены в %s", task_name, plots_dir / task_name)

    # 6. Генерация сводной таблицы и итогового отчёта
    report_path = save_results_and_report(
        tasks=tasks_to_run,
        all_task_results=all_task_results,
        results_dir=Path(output_dir),
    )
    logger.info("=== Готово! Итоговый отчёт сохранён: %s ===", report_path)
    return report_path


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(
        selected_tasks=args.tasks,
        quick=args.quick,
        epochs_override=args.epochs,
        device_str=args.device,
        output_dir=Path(args.output_dir),
        synthetic_test=args.synthetic_test,
    )
