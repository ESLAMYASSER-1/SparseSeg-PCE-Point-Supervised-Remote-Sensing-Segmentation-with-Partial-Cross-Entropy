import os
import sys
import argparse
import json
import numpy as np

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
from torch.utils.data import DataLoader

from src.data import (
    prepare_benchmark_dataset,
    RemoteSensingDataset,
    OpenEarthMapDataset,
    OPENEARTHMAP_CLASSES,
    get_transforms,
)
from src.models import build_model
from src.utils import PCELoss, PartialFocalLoss, PartialCrossEntropyLoss
from src.train import Trainer
from src.evaluation import evaluate_model, save_qualitative_predictions


LAND_COVER_CLASSES = [
    "Bare Soil",      # 0
    "Building",       # 1
    "Road",           # 2
    "Vegetation",     # 3
    "Water",          # 4
]


def run_training(args):
    # Select compute device
    if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()):
        device = torch.device("cuda")
        print(f"--- Running Training on GPU: {torch.cuda.get_device_name(0)} ---")
    else:
        device = torch.device("cpu")
        print(f"--- Running Training on CPU ---")

    # 1. Dataset Selection
    if args.dataset == "openearthmap":
        class_names = OPENEARTHMAP_CLASSES
        print(f"Using OpenEarthMap Dataset ({len(class_names)} classes) from '{args.data_dir}'")
        train_dataset = OpenEarthMapDataset(
            root_dir=args.data_dir,
            split="train",
            transform=get_transforms("train"),
            point_strategy=args.point_strategy,
            points_per_class=args.points_per_class,
            fraction=args.fraction,
            ignore_index=args.ignore_index,
        )
        val_dataset = OpenEarthMapDataset(
            root_dir=args.data_dir,
            split="val",
            transform=get_transforms("val"),
            point_strategy=args.point_strategy,
            points_per_class=args.points_per_class,
            fraction=args.fraction,
            ignore_index=args.ignore_index,
        )
    else:
        class_names = LAND_COVER_CLASSES
        train_img_dir = os.path.join(args.data_dir, "train", "images")
        train_mask_dir = os.path.join(args.data_dir, "train", "masks")
        val_img_dir = os.path.join(args.data_dir, "val", "images")
        val_mask_dir = os.path.join(args.data_dir, "val", "masks")

        if not os.path.exists(train_img_dir):
            print(f"Data not found at '{args.data_dir}'. Generating benchmark remote sensing dataset...")
            prepare_benchmark_dataset(
                output_dir=args.data_dir,
                num_train=args.num_train,
                num_val=args.num_val,
                tile_size=args.tile_size,
            )

        train_dataset = RemoteSensingDataset(
            images_dir=train_img_dir,
            masks_dir=train_mask_dir,
            transform=get_transforms("train"),
            point_strategy=args.point_strategy,
            points_per_class=args.points_per_class,
            fraction=args.fraction,
            ignore_index=args.ignore_index,
        )
        val_dataset = RemoteSensingDataset(
            images_dir=val_img_dir,
            masks_dir=val_mask_dir,
        transform=get_transforms("val"),
        point_strategy=args.point_strategy,
        points_per_class=args.points_per_class,
        fraction=args.fraction,
        ignore_index=args.ignore_index,
    )

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0
    )

    # 3. Model Architecture with ImageNet Pre-trained Transfer Learning
    model = build_model(
        num_classes=len(class_names),
        backbone=args.backbone,
        pretrained=args.pretrained,
    )

    # 4. Loss Function (Partial CE or Partial Focal CE - pfCE)
    if args.loss == "focal":
        criterion = PartialFocalLoss(
            gamma=args.gamma,
            ignore_index=args.ignore_index,
        )
        print(f"Using Partial Focal Cross-Entropy Loss (pfCE) with gamma={args.gamma}")
    else:
        criterion = PartialCrossEntropyLoss(
            ignore_index=args.ignore_index,
        )
        print("Using Standard Partial Cross-Entropy Loss (pCE)")

    # 5. Optimizer & LR Scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )

    # 6. Trainer Execution
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        num_classes=len(class_names),
        class_names=class_names,
        ignore_index=args.ignore_index,
        device=device,
        output_dir=args.output_dir,
    )

    history = trainer.train(num_epochs=args.epochs)
    return model, history


def run_experiments(args):
    """
    Executes the 2-factor experimental matrix comparing:
    - Factor 1: Point Annotation Budget (K=1 vs K=5 vs K=20 points/class)
    - Factor 2: Loss Formulation (Partial CE vs Partial Focal CE pfCE)
    """
    print("=" * 60)
    print("STARTING 2-FACTOR EXPERIMENTAL MATRIX (PDF TASK 3)")
    print("Factor 1: Point Density (1, 5, 20 points per class)")
    print("Factor 2: Loss Formulation (Partial CE vs Partial Focal CE)")
    print("=" * 60)

    # Ensure dataset exists
    if not os.path.exists(os.path.join(args.data_dir, "train", "images")):
        prepare_benchmark_dataset(
            output_dir=args.data_dir,
            num_train=args.num_train,
            num_val=args.num_val,
            tile_size=args.tile_size,
        )

    results = []
    trained_models = {}

    densities = [1, 5, 20]
    loss_types = ["ce", "focal"]

    for loss_name in loss_types:
        for k in densities:
            exp_id = f"{loss_name}_k{k}"
            print(f"\n>>> Running Experiment: {exp_id} (Loss: {loss_name}, K={k}) <<<")

            args.loss = loss_name
            args.points_per_class = k
            args.output_dir = os.path.join("checkpoints", exp_id)

            model, history = run_training(args)
            best_miou = history["val_mIoU"][np.argmax(history["val_mIoU"])] if history["val_mIoU"] else 0.0
            best_epoch = int(np.argmax(history["val_mIoU"])) + 1
            best_pixel_acc = history["val_pixel_acc"][best_epoch - 1]
            best_f1 = history["val_f1"][best_epoch - 1]

            trained_models[exp_id] = model
            results.append({
                "experiment": exp_id,
                "loss": "Partial Focal CE (pfCE)" if loss_name == "focal" else "Standard Partial CE (pCE)",
                "points_per_class": k,
                "best_mIoU": best_miou,
                "pixel_accuracy": best_pixel_acc,
                "macro_f1": best_f1,
                "best_epoch": best_epoch,
            })

    # Save summary results
    os.makedirs("reports", exist_ok=True)
    with open("reports/experiment_results.json", "w") as f:
        json.dump(results, f, indent=4)

    # Generate qualitative visualizations
    val_dataset = RemoteSensingDataset(
        images_dir=os.path.join(args.data_dir, "val", "images"),
        masks_dir=os.path.join(args.data_dir, "val", "masks"),
        transform=get_transforms("val"),
        point_strategy="points_per_class",
        points_per_class=5,
    )
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)
    save_qualitative_predictions(
        model_pce=trained_models.get("ce_k5"),
        model_pfce=trained_models.get("focal_k5"),
        data_loader=val_loader,
        output_dir="reports/figures",
        num_samples=4,
    )

    print("\n" + "=" * 60)
    print("EXPERIMENTAL RESULTS SUMMARY")
    print("=" * 60)
    for r in results:
        print(
            f"{r['experiment']:<15} | Loss: {r['loss']:<28} | K={r['points_per_class']} | "
            f"mIoU: {r['best_mIoU']:.4f} | Acc: {r['pixel_accuracy']:.4f} | F1: {r['macro_f1']:.4f}"
        )
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Point-Supervised Remote Sensing Segmentation (Landvisor Assignment)"
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="train",
        choices=["train", "evaluate", "experiments", "prepare_data"],
        help="Execution mode",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="benchmark",
        choices=["benchmark", "openearthmap"],
        help="Dataset to train on: 'benchmark' or 'openearthmap'",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Compute device: 'auto' (GPU if available, else CPU), 'cuda', or 'cpu'",
    )
    parser.add_argument(
        "--loss",
        type=str,
        default="focal",
        choices=["focal", "ce"],
        help="Loss function: 'focal' for pfCE (PDF requirement) or 'ce' for standard partial CE",
    )
    parser.add_argument("--gamma", type=float, default=2.0, help="Focal focusing parameter")
    parser.add_argument(
        "--point_strategy",
        type=str,
        default="points_per_class",
        choices=["points_per_class", "fraction", "points_per_image"],
        help="Point sampling strategy",
    )
    parser.add_argument("--points_per_class", type=int, default=5, help="Number of points per class")
    parser.add_argument("--fraction", type=float, default=0.01, help="Pixel fraction if strategy='fraction'")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--backbone", type=str, default="resnet18", help="Encoder backbone architecture")
    parser.add_argument("--pretrained", action="store_true", default=True, help="Use ImageNet pre-trained weights")
    parser.add_argument("--data_dir", type=str, default="data/remote_sensing_benchmark", help="Data directory")
    parser.add_argument("--num_train", type=int, default=50, help="Number of synthetic train tiles")
    parser.add_argument("--num_val", type=int, default=15, help="Number of synthetic val tiles")
    parser.add_argument("--tile_size", type=int, default=128, help="Tile resolution")
    parser.add_argument("--ignore_index", type=int, default=-1, help="Ignore index for unlabeled points")
    parser.add_argument("--output_dir", type=str, default="checkpoints/run_latest", help="Output directory")

    args = parser.parse_args()

    if args.mode == "prepare_data":
        prepare_benchmark_dataset(
            output_dir=args.data_dir,
            num_train=args.num_train,
            num_val=args.num_val,
            tile_size=args.tile_size,
        )
    elif args.mode == "train":
        run_training(args)
    elif args.mode == "experiments":
        import numpy as np  # Needed in run_experiments
        run_experiments(args)


if __name__ == "__main__":
    main()