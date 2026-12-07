"""
Модуль генерации сводной таблицы результатов (CSV) и итогового аналитического
отчёта (Markdown) с определением наилучших и наихудших методов и интерпретацией причин.
"""

from pathlib import Path
from typing import Dict, List
import pandas as pd

from config import VARIANT_NUMBER
from src.data.cifar100_loader import TaskDataset
from src.training.ml_trainer import ModelRunResult


def _interpret_method(model_name: str, is_best: bool) -> str:
    """Возвращает содержательную интерпретацию сильных/слабых сторон метода на изображениях."""
    if "CNN_Full" in model_name:
        return (
            "Полноценная CNN со слоями свёртки, MaxPooling, BatchNorm и Dropout извлекает "
            "иерархические пространственные признаки непосредственно из пикселей (32x32x3), "
            "устойчива к сдвигам и переобучению, поэтому закономерно показывает наивысшее качество."
        )
    if "CNN_MultiConv" in model_name:
        return (
            "Многослойная свёрточная сеть без pooling и нормализации хорошо выделяет локальные "
            "паттерны, однако при отсутствии BatchNorm/Dropout может сильнее переобучаться."
        )
    if "CNN_SingleConv" in model_name:
        return (
            "Одиночный свёрточный слой улавливает лишь простейшие границы и цветовые переходы "
            "и не способен формировать сложные высокоуровневые признаки объектов CIFAR-100."
        )
    if "SVM" in model_name:
        return (
            "Метод опорных векторов с RBF-ядром хорошо работает в сжатом пространстве признаков (PCA + цветовые гистограммы) "
            "при невысокой размерности, формируя нелинейные разделяющие гиперплоскости."
        )
    if "GradientBoosting" in model_name:
        return (
            "Градиентный бустинг последовательно корректирует ошибки предыдущих деревьев, "
            "обеспечивая высокое качество на табличных признаках (PCA + гистограммы)."
        )
    if "RandomForest" in model_name or "Bagging" in model_name:
        return (
            "Ансамбль деревьев снижает дисперсию (переобучение) одиночного дерева, "
            "но на изображениях всё равно ограничен качеством ручных/PCA признаков."
        )
    if "DecisionTree" in model_name:
        return (
            "Одиночное дерево решений склонно к переобучению и строит разделения параллельно осям признаков, "
            "что плохо подходит для сложных визуальных паттернов цветных изображений."
            if not is_best
            else "Одиночное дерево смогло выделить наиболее выраженные цветовые/PCA-признаки."
        )
    if "KNN" in model_name:
        return (
            "Метод k ближайших соседей чувствителен к проклятию размерности, шуму фона "
            "и сдвигам объектов на изображении, так как опирается на попиксельные/PCA расстояния."
            if not is_best
            else "Локальная близость в пространстве PCA-признаков оказалась достаточно информативной."
        )
    return "Результаты определяются соответствием индуктивного смещения модели структуре визуальных данных."


def save_results_and_report(
    tasks: Dict[str, TaskDataset],
    all_task_results: Dict[str, Dict[str, ModelRunResult]],
    results_dir: Path,
) -> Path:
    """Сохраняет сводную таблицу summary_metrics.csv и аналитический отчёт report.md."""
    results_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict] = []

    for task_name, model_results in all_task_results.items():
        for model_name, res in model_results.items():
            rows.append({
                "task": task_name,
                "model_group": res.model_group,
                "model_name": model_name,
                "test_accuracy": round(res.accuracy, 4),
                "secondary_metric": res.secondary_metric_name,
                "secondary_value": round(res.secondary_metric_value, 4),
                "num_params_cnn": res.num_params if res.model_group == "CNN" else "",
                "train_time_sec": round(res.train_time_sec, 2),
                "best_params": str(res.best_params),
            })

    df = pd.DataFrame(rows)
    csv_path = results_dir / "summary_metrics.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    # Формирование Markdown-отчёта
    md_lines: List[str] = [
        f"# Отчёт по лабораторной работе №3 (Классификация. CNN. CIFAR-100) — Вариант {VARIANT_NUMBER}",
        "",
        "## 1. Постановка задач (Вариант 12)",
        "- **Задача 1 (Бинарная классификация):** суперкласс `large omnivores and herbivores` против всех остальных.",
        "- **Задача 2 (Многоклассовая, категориальные метки):** `elephant`, `chimpanzee`, `kangaroo`.",
        "- **Задача 3 (Многоклассовая, One-Hot кодирование):** `elephant`, `chimpanzee`, `kangaroo`.",
        "- **Задача 4 (Многометочная, суперкласс + точный класс):** `whale` (`aquatic mammals`), `ray` (`fish`), `cloud` (`large natural outdoor scenes`), `roses` (`flowers`).",
        "",
        "## 2. Сводная таблица результатов (Test Accuracy)",
        "",
        df.to_markdown(index=False),
        "",
        "## 3. Сравнение числа внутренних параметров CNN",
        "",
    ]

    # Таблица параметров CNN из первой доступной задачи с CNN
    for task_name, model_results in all_task_results.items():
        cnn_only = [r for r in model_results.values() if r.model_group == "CNN"]
        if cnn_only:
            md_lines.append(f"Пример для задачи `{task_name}`:")
            md_lines.append("")
            md_lines.append("| Архитектура CNN | Число обучаемых параметров | Test Accuracy |")
            md_lines.append("|---|---:|---:|")
            for r in cnn_only:
                md_lines.append(f"| {r.model_name} | {r.num_params:,} | {r.accuracy:.4f} |")
            md_lines.append("")
            break

    md_lines.append("## 4. Наилучшие и наихудшие методы по каждой задаче и интерпретация")
    md_lines.append("")

    for task_name, model_results in all_task_results.items():
        if not model_results:
            continue
        sorted_res = sorted(model_results.values(), key=lambda r: r.accuracy, reverse=True)
        best = sorted_res[0]
        worst = sorted_res[-1]
        task_title = tasks[task_name].task_title if task_name in tasks else task_name

        md_lines.extend([
            f"### {task_title}",
            f"- **Наилучший метод:** `{best.model_name}` ({best.model_group}) — **Test Accuracy = {best.accuracy:.4f}** ({best.secondary_metric_name} = {best.secondary_metric_value:.4f}).",
            f"  *Интерпретация:* {_interpret_method(best.model_name, is_best=True)}",
            f"- **Наихудший метод:** `{worst.model_name}` ({worst.model_group}) — **Test Accuracy = {worst.accuracy:.4f}** ({worst.secondary_metric_name} = {worst.secondary_metric_value:.4f}).",
            f"  *Интерпретация:* {_interpret_method(worst.model_name, is_best=False)}",
            f"- Графики матриц ошибок, сравнения точности и кривых обучения сохранены в `results/plots/{task_name}/`.",
            "",
        ])

    report_path = results_dir / "report.md"
    report_path.write_text("\n".join(md_lines), encoding="utf-8")
    return report_path
