import torch
from torch import nn


class TemporalCNN(nn.Module):
    """CNN frame embeddings followed by a GRU and time-gap features."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.temporal = nn.GRU(
            input_size=129,
            hidden_size=128,
            num_layers=1,
            batch_first=True,
        )
        self.regressor = nn.Sequential(
            nn.Dropout(p=0.25),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, images: torch.Tensor, time_deltas: torch.Tensor) -> torch.Tensor:
        batch, sequence, channels, height, width = images.shape
        encoded = self.encoder(images.reshape(batch * sequence, channels, height, width))
        encoded = encoded.reshape(batch, sequence, -1)
        features = torch.cat((encoded, time_deltas.unsqueeze(-1)), dim=-1)
        outputs, _ = self.temporal(features)
        return self.regressor(outputs[:, -1]).squeeze(-1)
