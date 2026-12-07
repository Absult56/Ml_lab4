"""
Свёрточные нейронные сети на PyTorch (п. 3 задания):
  3.1. SingleConvCNN — одиночный свёрточный слой + ReLU + полносвязные слои.
  3.2. MultiConvCNN  — несколько свёрточных слоёв (без pooling, с stride=2 для уменьшения размерности) + ReLU + FC.
  3.3. FullCNN       — свёрточные слои + BatchNorm2d + MaxPool2d + Dropout + FC.
Все сети принимают вход размера (B, 3, 32, 32) и выдают out_dim логитов.
"""

from typing import Dict
import torch
import torch.nn as nn


class SingleConvCNN(nn.Module):
    """
    3.1. Архитектура с одиночным свёрточным слоем.
    Conv2d(3 -> 16, kernel=3, stride=2, padding=1) -> ReLU -> Flatten -> FC(16*16*16 -> 128) -> ReLU -> FC(128 -> out_dim)
    """

    def __init__(self, out_dim: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 16 * 16, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


class MultiConvCNN(nn.Module):
    """
    3.2. Архитектура с несколькими свёрточными слоями (без слоёв pooling и нормализации).
    Используется stride=2 для плавного уменьшения пространственного разрешения 32 -> 16 -> 8 -> 4.
    """

    def __init__(self, out_dim: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),   # (32, 16, 16)
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # (64, 8, 8)
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1), # (128, 4, 4)
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


class FullCNN(nn.Module):
    """
    3.3. Полноценная свёрточная нейронная сеть:
    Свёрточные блоки (Conv2d + BatchNorm2d + ReLU) + MaxPool2d + Dropout + FC.
    """

    def __init__(self, out_dim: int):
        super().__init__()
        self.features = nn.Sequential(
            # Блок 1: 32x32 -> 16x16
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=0.15),

            # Блок 2: 16x16 -> 8x8
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=0.25),

            # Блок 3: 8x8 -> 4x4
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=0.25),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.4),
            nn.Linear(256, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def count_parameters(model: nn.Module) -> int:
    """Подсчитывает общее число обучаемых внутренних параметров модели."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_cnn_models(out_dim: int) -> Dict[str, nn.Module]:
    """Создаёт словарь всех 3 архитектур CNN для заданной размерности выхода."""
    return {
        "CNN_SingleConv": SingleConvCNN(out_dim=out_dim),
        "CNN_MultiConv": MultiConvCNN(out_dim=out_dim),
        "CNN_Full_Pool_BN": FullCNN(out_dim=out_dim),
    }
