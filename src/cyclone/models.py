import timm
from torch import nn

from cyclone.architectures import (
    BaselineCNN,
    CustomDeepCNN,
    CustomResidualCNN,
    TemporalCNN,
)


class TimmRegressor(nn.Module):
    """Adapt a pretrained timm image classifier to scalar regression."""

    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone

    def forward(self, images):
        return self.backbone(images).squeeze(-1)


PRETRAINED_MODELS = {
    "convnext_tiny",
    "resnet50",
    "efficientnet_b0",
    "densenet121",
}


def model_channels(model_name: str) -> int:
    if model_name in {
        "baseline",
        "BaselineCNN",
        "custom_deep",
        "custom_residual",
        "temporal",
    }:
        return 1
    if model_name in PRETRAINED_MODELS:
        return 3
    raise ValueError(f"Modèle inconnu : {model_name}")


def build_model(model_name: str, pretrained: bool = True) -> nn.Module:
    if model_name in {"baseline", "BaselineCNN"}:
        return BaselineCNN()
    if model_name == "custom_deep":
        return CustomDeepCNN()
    if model_name == "custom_residual":
        return CustomResidualCNN()
    if model_name == "temporal":
        return TemporalCNN()
    if model_name in PRETRAINED_MODELS:
        backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=1,
            in_chans=3,
        )
        return TimmRegressor(backbone)
    raise ValueError(f"Modèle inconnu : {model_name}")
