"""
Конфигурация лабораторной работы №3 (Классификация. Свёрточные нейронные сети).
Датасет: CIFAR-100.
Вариант выполнения: 12.
"""

from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List


# Пути проекта
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
MODELS_DIR = RESULTS_DIR / "saved_models"

# URL официального архива CIFAR-100 (резервный источник, если нет torchvision)
CIFAR100_URL = "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz"

# Воспроизводимость
RANDOM_SEED = 42

# =============================================================================
# ПАРАМЕТРЫ ВАРИАНТА 12
# =============================================================================
VARIANT_NUMBER = 12

# Задача 1: Бинарная классификация (целевой суперкласс против всех остальных)
BINARY_TARGET_SUPERCLASS = "large_omnivores_and_herbivores"
# При обучении классических ML-моделей (SVM, KNN, GB) на всех 50 000 изображениях
# возникает сильный дисбаланс (2500 vs 47500) и высокое время обучения.
# При BINARY_BALANCE_TRAIN=True формируется сбалансированная обучающая выборка
# (все позитивные + равное число стратифицированно выбранных негативных).
BINARY_BALANCE_TRAIN = True
BINARY_BALANCE_TEST = False  # Тестирование на полной (или сбалансированной) тестовой выборке

# Задача 2 и 3: Многоклассовая классификация (категориальные метки и one-hot)
MULTICLASS_CLASSES: List[str] = ["elephant", "chimpanzee", "kangaroo"]

# Задача 4: Многометочная (multilabel) классификация (суперкласс + точный класс)
# Примечание: в оригинальном файле meta датасета CIFAR-100 класс 'roses' назван 'rose'.
MULTILABEL_FINE_CLASSES: List[str] = ["whale", "ray", "cloud", "rose"]
MULTILABEL_DISPLAY_MAP: Dict[str, str] = {
    "whale": "whale",
    "ray": "ray",
    "cloud": "cloud",
    "rose": "roses",
}

# Нормализация алиасов (если в условии использовано множественное число или пробелы)
CLASS_ALIASES: Dict[str, str] = {
    "roses": "rose",
    "large omnivores and herbivores": "large_omnivores_and_herbivores",
    "aquatic mammals": "aquatic_mammals",
    "large natural outdoor scenes": "large_natural_outdoor_scenes",
}


@dataclass
class PreprocessingConfig:
    """Настройки предобработки признаков для классических и ансамблевых ML-методов."""
    use_color_histograms: bool = True
    hist_bins: int = 16
    use_pca: bool = True
    pca_components: int = 128  # Сжатие 3072 пикселей + гистограмм для ускорения и снижения шума


@dataclass
class MLConfig:
    """Настройки обучения и подбора гиперпараметров для классических и ансамблевых методов."""
    cv_folds: int = 3
    n_jobs: int = -1
    quick_mode: bool = False  # Уменьшенная сетка гиперпараметров для быстрого прогона


@dataclass
class CNNConfig:
    """Настройки обучения свёрточных нейронных сетей (PyTorch)."""
    batch_size: int = 64
    epochs: int = 20
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    val_split: float = 0.15
    num_workers: int = 0
    device: str = "auto"  # 'auto', 'cuda', 'mps', 'cpu'


PREPROCESSING_CFG = PreprocessingConfig()
ML_CFG = MLConfig()
CNN_CFG = CNNConfig()
