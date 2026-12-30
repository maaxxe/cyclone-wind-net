import torch
from torch import nn


class CustomDeepCNN(nn.Module):
    """Five-block grayscale CNN initialized and trained from scratch."""

    def __init__(self) -> None:
        super().__init__()
        layers = []
        in_channels = 1
        channels = (32, 64, 128, 256, 512)
        for index, out_channels in enumerate(channels):
            layers.extend(
                [
                    nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.GELU(),
                ]
            )
            if index < len(channels) - 1:
                layers.append(nn.MaxPool2d(2))
            in_channels = out_channels
        layers.extend([nn.AdaptiveAvgPool2d(1), nn.Flatten()])
        self.features = nn.Sequential(*layers)
        self.regressor = nn.Sequential(
            nn.Dropout(p=0.35),
            nn.Linear(channels[-1], 1),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.regressor(self.features(images)).squeeze(1)
