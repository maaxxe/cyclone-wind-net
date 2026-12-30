import argparse
import csv
import os
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from cyclone.config import PROJECT_ROOT, RUNS_DIR, SPLIT_DIR, project_path
from cyclone.data import CycloneDataset, CycloneSequenceDataset
from cyclone.models import build_model, model_channels


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def regression_metrics(predictions: torch.Tensor, targets: torch.Tensor) -> dict[str, float]:
    errors = predictions.float() - targets.float()
    return {
        "mae": errors.abs().mean().item(),
        "rmse": errors.square().mean().sqrt().item(),
    }


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    use_amp: bool = False,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    criterion = nn.MSELoss()
    total_loss = 0.0
    total = 0
    predictions_all = []
    targets_all = []
    started_at = time.perf_counter()
    report_every = max(1, len(loader) // 20)
    phase = "train" if training else "val"

    with torch.set_grad_enabled(training):
        for step, batch in enumerate(loader, start=1):
            if len(batch) == 3:
                images, time_deltas, targets = batch
                time_deltas = time_deltas.to(device, non_blocking=True)
            else:
                images, targets = batch
                time_deltas = None
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                predictions = model(images, time_deltas) if time_deltas is not None else model(images)
                loss = criterion(predictions, targets)

            if training:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None and use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            batch_size = targets.size(0)
            total_loss += loss.item() * batch_size
            total += batch_size
            predictions_all.append(predictions.detach().cpu())
            targets_all.append(targets.detach().cpu())
            if step % report_every == 0 or step == len(loader):
                elapsed = time.perf_counter() - started_at
                print(
                    f"  {phase} {step}/{len(loader)} batches "
                    f"({100 * step / len(loader):.0f}%) | "
                    f"temps {elapsed / 60:.1f} min",
                    flush=True,
                )

    predictions = torch.cat(predictions_all)
    targets = torch.cat(targets_all)
    return {
        "loss": total_loss / total,
        **regression_metrics(predictions, targets),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Entraîner un modèle de régression cyclone.")
    parser.add_argument("--train-csv", default=str(SPLIT_DIR / "train.csv"))
    parser.add_argument("--val-csv", default=str(SPLIT_DIR / "val.csv"))
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--model",
        choices=(
            "baseline",
            "custom_deep",
            "custom_residual",
            "resnet50",
            "efficientnet_b0",
            "densenet121",
            "convnext_tiny",
            "temporal",
        ),
        default="baseline",
    )
    parser.add_argument(
        "--pretrained",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Utiliser les poids ImageNet pour ResNet-50, EfficientNet-B0, DenseNet121 et ConvNeXt-Tiny",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--sequence-length", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--limit-train", type=int, default=None, help="Limiter le split train pour un essai rapide")
    parser.add_argument("--limit-val", type=int, default=None, help="Limiter la validation pour un essai rapide")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto, cpu ou cuda")
    parser.add_argument("--no-amp", action="store_true", help="Désactiver la précision mixte CUDA")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reprendre depuis last.pt dans le dossier de sortie",
    )
    return parser.parse_args()


def save_checkpoint(path, checkpoint: dict) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint, temporary_path)
    os.replace(temporary_path, path)


def rng_state() -> dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(
        torch.as_tensor(state["torch"], dtype=torch.uint8, device="cpu")
    )
    if "cuda" in state and torch.cuda.is_available():
        cuda_states = [
            torch.as_tensor(rng, dtype=torch.uint8, device="cpu")
            for rng in state["cuda"]
        ]
        torch.cuda.set_rng_state_all(cuda_states)


def main() -> None:
    args = parse_args()
    if args.epochs < 1:
        raise ValueError("--epochs doit être supérieur ou égal à 1.")
    if args.batch_size is not None and args.batch_size < 1:
        raise ValueError("--batch-size doit être supérieur ou égal à 1.")
    imagenet_models = {"resnet50", "efficientnet_b0", "densenet121", "convnext_tiny"}
    pretrained_for_model = args.pretrained and args.model in imagenet_models
    if args.batch_size is None:
        if args.model in imagenet_models or args.model == "temporal":
            args.batch_size = 8
        elif args.model == "custom_deep":
            args.batch_size = 16
        elif args.model == "custom_residual":
            args.batch_size = 8
        else:
            args.batch_size = 32
    if args.learning_rate is None:
        args.learning_rate = 1e-4 if args.model in imagenet_models else 1e-3
    seed_everything(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA demandé mais indisponible dans PyTorch.")

    channels = model_channels(args.model)
    imagenet_normalize = pretrained_for_model
    if args.model == "temporal":
        train_dataset = CycloneSequenceDataset(
            args.train_csv,
            sequence_length=args.sequence_length,
            image_size=args.image_size,
            augment=False,
        )
        val_dataset = CycloneSequenceDataset(
            args.val_csv,
            sequence_length=args.sequence_length,
            image_size=args.image_size,
            augment=False,
        )
    else:
        train_dataset = CycloneDataset(
            args.train_csv,
            args.image_size,
            augment=True,
            channels=channels,
            imagenet_normalize=imagenet_normalize,
        )
        val_dataset = CycloneDataset(
            args.val_csv,
            args.image_size,
            augment=False,
            channels=channels,
            imagenet_normalize=imagenet_normalize,
        )
    if args.limit_train is not None:
        count = min(args.limit_train, len(train_dataset))
        indices = torch.randperm(len(train_dataset), generator=torch.Generator().manual_seed(args.seed))[:count]
        train_dataset = Subset(train_dataset, indices.tolist())
    if args.limit_val is not None:
        count = min(args.limit_val, len(val_dataset))
        indices = torch.arange(count).tolist()
        val_dataset = Subset(val_dataset, indices)
    loader_options = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.num_workers > 0,
    }
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_options)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_options)

    model = build_model(
        args.model,
        pretrained=pretrained_for_model and not args.resume,
    ).to(device)
    use_amp = device.type == "cuda" and not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    output_dir = project_path(args.output_dir or RUNS_DIR / args.model)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "best.pt"
    last_checkpoint_path = output_dir / "last.pt"
    history_path = output_dir / "history.csv"
    best_rmse = float("inf")
    start_epoch = 1
    run_config = {
        "train_csv": str(project_path(args.train_csv)),
        "val_csv": str(project_path(args.val_csv)),
        "model": args.model,
        "pretrained": pretrained_for_model,
        "sequence_length": args.sequence_length if args.model == "temporal" else None,
        "amp": use_amp,
        "batch_size": args.batch_size,
        "image_size": args.image_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "limit_train": args.limit_train,
        "limit_val": args.limit_val,
    }

    if args.resume:
        if not last_checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint de reprise introuvable : {last_checkpoint_path}")
        checkpoint = torch.load(last_checkpoint_path, map_location=device, weights_only=False)
        if checkpoint.get("run_config") != run_config:
            raise ValueError(
                "La configuration actuelle ne correspond pas au checkpoint. "
                "Reprends avec les mêmes splits, batch, taille d’image et paramètres; "
                "--epochs peut être augmenté."
            )
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if "scaler_state_dict" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_rmse = float(checkpoint["best_val_rmse"])
        if checkpoint_path.is_file():
            best_checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            best_rmse = min(best_rmse, float(best_checkpoint["val_rmse"]))
        restore_rng_state(checkpoint["rng_state"])
        print(f"Reprise depuis l’époque {start_epoch - 1} : {last_checkpoint_path}")

    print(f"Appareil : {device}")
    print(f"Images : train={len(train_dataset)}, validation={len(val_dataset)}")
    print(f"Meilleur checkpoint : {checkpoint_path}")
    print(f"Dernier checkpoint : {last_checkpoint_path}")

    history_mode = "a" if args.resume and history_path.exists() else "w"
    with history_path.open(history_mode, newline="") as history_file:
        writer = csv.DictWriter(
            history_file,
            fieldnames=("epoch", "train_loss", "train_mae", "train_rmse", "val_loss", "val_mae", "val_rmse"),
        )
        if history_mode == "w" or history_file.tell() == 0:
            writer.writeheader()

        for epoch in range(start_epoch, args.epochs + 1):
            train_metrics = run_epoch(model, train_loader, device, optimizer, scaler, use_amp)
            val_metrics = run_epoch(model, val_loader, device, scaler=scaler, use_amp=use_amp)
            record = {
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "train_mae": train_metrics["mae"],
                "train_rmse": train_metrics["rmse"],
                "val_loss": val_metrics["loss"],
                "val_mae": val_metrics["mae"],
                "val_rmse": val_metrics["rmse"],
            }
            writer.writerow(record)
            history_file.flush()
            print(
                f"Époque {epoch:02d}/{args.epochs} | "
                f"train RMSE {train_metrics['rmse']:.3f} | "
                f"val MAE {val_metrics['mae']:.3f} | "
                f"val RMSE {val_metrics['rmse']:.3f}"
            )

            improved = val_metrics["rmse"] < best_rmse
            if improved:
                best_rmse = val_metrics["rmse"]
                save_checkpoint(
                    checkpoint_path,
                    {
                        "model_state_dict": model.state_dict(),
                        "epoch": epoch,
                        "val_mae": val_metrics["mae"],
                        "val_rmse": val_metrics["rmse"],
                        "image_size": args.image_size,
                        "sequence_length": args.sequence_length if args.model == "temporal" else None,
                        "seed": args.seed,
                        "model_name": args.model,
                        "pretrained": pretrained_for_model,
                    },
                )

            save_checkpoint(
                last_checkpoint_path,
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scaler_state_dict": scaler.state_dict(),
                    "epoch": epoch,
                    "best_val_rmse": best_rmse,
                    "val_mae": val_metrics["mae"],
                    "val_rmse": val_metrics["rmse"],
                    "image_size": args.image_size,
                    "sequence_length": args.sequence_length if args.model == "temporal" else None,
                    "seed": args.seed,
                    "model_name": args.model,
                    "pretrained": pretrained_for_model,
                    "run_config": run_config,
                    "rng_state": rng_state(),
                },
            )

    print(f"Meilleure RMSE validation : {best_rmse:.3f} nœuds")
    print(f"Dernière époque terminée : {max(start_epoch - 1, args.epochs)}")
    print(f"Historique : {history_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
