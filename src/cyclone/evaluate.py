import argparse

import pandas as pd
import torch
from torch.utils.data import DataLoader

from cyclone.config import PROJECT_ROOT, RUNS_DIR, SPLIT_DIR, project_path
from cyclone.data import CycloneDataset, CycloneSequenceDataset
from cyclone.models import build_model, model_channels
from cyclone.train import regression_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Évaluer un checkpoint cyclone.")
    parser.add_argument("--checkpoint", default=str(RUNS_DIR / "baseline" / "best.pt"))
    parser.add_argument("--split-csv", default=str(SPLIT_DIR / "test.csv"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="auto", help="auto, cpu ou cuda")
    parser.add_argument("--predictions-csv", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA demandé mais indisponible dans PyTorch.")

    checkpoint_path = project_path(args.checkpoint)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    image_size = int(checkpoint.get("image_size", 224))
    model_name = checkpoint.get("model_name", "baseline")
    pretrained = bool(checkpoint.get("pretrained", False))
    if model_name == "temporal":
        dataset = CycloneSequenceDataset(
            args.split_csv,
            sequence_length=int(checkpoint.get("sequence_length", 4)),
            image_size=image_size,
            augment=False,
        )
    else:
        dataset = CycloneDataset(
            args.split_csv,
            image_size=image_size,
            augment=False,
            channels=model_channels(model_name),
            imagenet_normalize=model_name in {
                "convnext_tiny",
                "resnet50",
                "efficientnet_b0",
                "densenet121",
            }
            and pretrained,
        )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )

    # Le checkpoint contient déjà tous les poids; ne pas télécharger ImageNet ici.
    model = build_model(model_name, pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    predictions = []
    targets = []
    with torch.inference_mode():
        for batch in loader:
            if model_name == "temporal":
                images, time_deltas, batch_targets = batch
                images = images.to(device, non_blocking=True)
                time_deltas = time_deltas.to(device, non_blocking=True)
            else:
                images, batch_targets = batch
                images = images.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                if model_name == "temporal":
                    batch_predictions = model(images, time_deltas)
                else:
                    batch_predictions = model(images)
            predictions.extend(batch_predictions.cpu().tolist())
            targets.extend(batch_targets.tolist())

    metrics = regression_metrics(torch.tensor(predictions), torch.tensor(targets))
    label = "Séquences évaluées" if model_name == "temporal" else "Images évaluées"
    print(f"{label} : {len(dataset)}")
    print(f"Modèle : {model_name}")
    print(f"MAE : {metrics['mae']:.3f} nœuds")
    print(f"RMSE : {metrics['rmse']:.3f} nœuds")

    if args.predictions_csv:
        output_path = project_path(args.predictions_csv)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        results = dataset.rows.copy()
        results["prediction"] = predictions
        results["absolute_error"] = (results["wind_speed"] - results["prediction"]).abs()
        results.to_csv(output_path, index=False)
        print(f"Prédictions : {output_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
