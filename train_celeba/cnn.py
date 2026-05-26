import torch
import torch.nn as nn
from torchvision import models


class CelebACNN(nn.Module):
    """Simple CNN for binary CelebA classification (Blond vs Not-Blond).

    Mirrors cnn.py (MNIST) but adapted for 3×64×64 RGB inputs.
    The spatial progression is:
        Input  →  64×64
        block1 →  32×32  (32  ch)
        block2 →  16×16  (64  ch)
        block3 →   8×8   (128 ch)
        block4 →   1×1   (256 ch, via AdaptiveAvgPool)
        classifier: 256 → 256 → num_classes

    GradCAM target: block4[0] (the Conv before AdaptiveAvgPool), fires at 8×8.
    """

    def __init__(self, num_classes: int = 2):
        super().__init__()

        # Block 1: 3 → 32 ch, 64×64 → 32×32
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),            # → 32×32
            nn.Dropout2d(0.25),
        )

        # Block 2: 32 → 64 ch, 32×32 → 16×16
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),            # → 16×16
            nn.Dropout2d(0.25),
        )

        # Block 3: 64 → 128 ch, 16×16 → 8×8
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),            # → 8×8
            nn.Dropout2d(0.25),
        )

        self.block4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),            # → 8×8
            nn.Dropout2d(0.25),
        )

        # Block 5: 256 → 512 ch, 8×8 → 1×1 (via AdaptiveAvgPool)
        # Single conv mirrors cnn.py's block4; GAP replaces MaxPool since
        # 8×8 doesn't reduce cleanly to 1×1 with stride-2 pooling.
        self.block5 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, padding=1),  # fires at 8×8 — GradCAM target
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),    # → 512x1x1
            nn.Dropout(0.25),
        )

        # Classifier: 512 → 512 → num_classes  (mirrors cnn.py)
        self.classifier = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x
