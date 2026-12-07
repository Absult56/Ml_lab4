"""
Автономный smoke-тест всего пайплайна (все 4 задачи + все 9 моделей + графики + отчёт)
на синтетических данных формата CIFAR-100.
Запуск: python -m tests.test_pipeline
"""

from pathlib import Path
import shutil
import tempfile

from main import run_pipeline


def test_full_pipeline_synthetic():
    tmp_dir = Path(tempfile.mkdtemp(prefix="lab3_smoke_"))
    try:
        report_path = run_pipeline(
            selected_tasks=["binary", "multiclass_cat", "multiclass_onehot", "multilabel"],
            quick=True,
            epochs_override=2,
            device_str="cpu",
            output_dir=tmp_dir,
            synthetic_test=True,
        )
        assert report_path.exists(), "Файл report.md не был создан!"
        assert (tmp_dir / "summary_metrics.csv").exists(), "Файл summary_metrics.csv не был создан!"

        for task_name in ["binary", "multiclass_cat", "multiclass_onehot", "multilabel"]:
            task_plots = tmp_dir / "plots" / task_name
            assert (task_plots / "accuracy_comparison.png").exists(), f"Нет графика accuracy для {task_name}"
            assert (task_plots / "cnn_learning_curves.png").exists(), f"Нет кривых обучения CNN для {task_name}"
            assert (task_plots / "cnn_parameters_comparison.png").exists(), f"Нет графика параметров CNN для {task_name}"
            cm_files = list((task_plots / "confusion_matrices").glob("*.png"))
            assert len(cm_files) >= 9, f"Ожидалось >= 9 матриц ошибок для {task_name}, найдено {len(cm_files)}"

        print("SMOKE TEST PASSED! Все 4 задачи, 9 моделей, графики и отчёт отработали без ошибок.")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    test_full_pipeline_synthetic()
