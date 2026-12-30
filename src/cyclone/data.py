from pathlib import Path
import math

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from cyclone.config import PROJECT_ROOT


def build_transform(
    image_size: int,
    augment: bool = False,
    channels: int = 1,
    imagenet_normalize: bool = False,
) -> transforms.Compose:
    if channels not in (1, 3):
        raise ValueError("Le nombre de canaux doit être 1 ou 3.")
    steps = [transforms.Grayscale(num_output_channels=channels)]
    if augment:
        steps.append(
            transforms.RandomAffine(
                degrees=10,
                translate=(0.05, 0.05),
                fill=0,
            )
        )
    steps.extend([transforms.Resize((image_size, image_size)), transforms.ToTensor()])
    if imagenet_normalize and channels == 3:
        steps.append(
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            )
        )
    else:
        steps.append(transforms.Normalize(mean=(0.5,) * channels, std=(0.5,) * channels))
    return transforms.Compose(steps)


class CycloneDataset(Dataset):
    """Image/target pairs read from one of the project split CSV files."""

    def __init__(
        self,
        csv_path: str | Path,
        image_size: int = 224,
        augment: bool = False,
        channels: int = 1,
        imagenet_normalize: bool = False,
    ) -> None:
        self.csv_path = Path(csv_path)
        if not self.csv_path.is_absolute():
            self.csv_path = PROJECT_ROOT / self.csv_path
        self.rows = pd.read_csv(self.csv_path)

        required = {"image", "wind_speed"}
        missing = required - set(self.rows.columns)
        if missing:
            raise ValueError(f"Colonnes manquantes dans {self.csv_path}: {sorted(missing)}")
        if self.rows.empty:
            raise ValueError(f"Le split est vide : {self.csv_path}")
        if self.rows[["image", "wind_speed"]].isna().any().any():
            raise ValueError(f"Chemin ou label manquant dans {self.csv_path}")

        self.transform = build_transform(
            image_size=image_size,
            augment=augment,
            channels=channels,
            imagenet_normalize=imagenet_normalize,
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.rows.iloc[index]
        image_path = Path(row["image"]).expanduser()
        if not image_path.is_absolute():
            image_path = PROJECT_ROOT / image_path
        with Image.open(image_path) as image:
            image_tensor = self.transform(image.convert("L"))
        target = torch.tensor(float(row["wind_speed"]), dtype=torch.float32)
        return image_tensor, target


class CycloneSequenceDataset(Dataset):
    """Overlapping, time-ordered windows that stay within one storm."""

    def __init__(
        self,
        csv_path: str | Path,
        sequence_length: int = 4,
        image_size: int = 224,
        augment: bool = False,
    ) -> None:
        self.csv_path = Path(csv_path)
        if not self.csv_path.is_absolute():
            self.csv_path = PROJECT_ROOT / self.csv_path
        if sequence_length < 2:
            raise ValueError("La longueur de séquence doit être au moins 2.")
        self.sequence_length = sequence_length
        self.frames = pd.read_csv(self.csv_path)
        required = {"image", "wind_speed", "storm_id", "relative_time"}
        missing = required - set(self.frames.columns)
        if missing:
            raise ValueError(f"Colonnes manquantes dans {self.csv_path}: {sorted(missing)}")
        if self.frames.empty or self.frames[list(required)].isna().any().any():
            raise ValueError(f"Séquences impossibles : données vides ou incomplètes dans {self.csv_path}")

        self.frames["relative_time"] = pd.to_numeric(self.frames["relative_time"], errors="raise")
        self.frames = self.frames.sort_values(
            ["storm_id", "relative_time", "image"], kind="stable"
        ).reset_index(drop=True)
        windows = []
        for _, storm in self.frames.groupby("storm_id", sort=False):
            indices = storm.index.to_numpy()
            if len(indices) < sequence_length:
                continue
            for end in range(sequence_length - 1, len(indices)):
                windows.append(indices[end - sequence_length + 1 : end + 1])
        if not windows:
            raise ValueError(
                f"Aucune tempête n’a {sequence_length} images dans {self.csv_path}"
            )

        self.windows = windows
        target_indices = [window[-1] for window in windows]
        self.rows = self.frames.iloc[target_indices].reset_index(drop=True)
        self.transform = build_transform(image_size=image_size, augment=augment, channels=1)

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        indices = self.windows[index]
        window = self.frames.iloc[indices]
        image_tensors = []
        for relative_path in window["image"]:
            image_path = Path(relative_path).expanduser()
            if not image_path.is_absolute():
                image_path = PROJECT_ROOT / image_path
            with Image.open(image_path) as image:
                image_tensors.append(self.transform(image.convert("L")))

        times = window["relative_time"].to_numpy(dtype="float64")
        # Les unités source sont des secondes. log1p garde les vrais écarts
        # temporels tout en limitant l’amplitude des longues interruptions.
        delta_hours = [0.0]
        delta_hours.extend(
            math.log1p(max(0.0, float(later - earlier)) / 3600.0)
            for earlier, later in zip(times[:-1], times[1:])
        )
        images = torch.stack(image_tensors)
        deltas = torch.tensor(delta_hours, dtype=torch.float32)
        target = torch.tensor(float(window.iloc[-1]["wind_speed"]), dtype=torch.float32)
        return images, deltas, target
