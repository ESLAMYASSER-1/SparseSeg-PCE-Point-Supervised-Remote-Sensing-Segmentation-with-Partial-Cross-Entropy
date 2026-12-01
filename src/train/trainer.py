import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Optional, Dict, Any, List
from tqdm import tqdm

from ..utils.Metrics import SegmentationEvaluator


class Trainer:
    """
    Point-Supervised Remote Sensing Segmentation Trainer.
    Trains the network using sparse point labels (PCE / pfCE loss)
    and validates performance against dense full ground-truth masks.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any] = None,
        num_classes: int = 5,
        class_names: Optional[List[str]] = None,
        ignore_index: int = -1,
        device: Optional[torch.device] = None,
        output_dir: str = "checkpoints",
    ):
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion.to(self.device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.num_classes = num_classes
        self.class_names = class_names
        self.ignore_index = ignore_index
        self.output_dir = output_dir

        os.makedirs(self.output_dir, exist_ok=True)
        self.evaluator = SegmentationEvaluator(
            num_classes=num_classes,
            ignore_index=ignore_index,
            class_names=class_names,
        )

        self.history = {
            "train_loss": [],
            "val_loss": [],
            "val_mIoU": [],
            "val_pixel_acc": [],
            "val_f1": [],
            "per_class_iou": [],
        }
        self.best_mIoU = -1.0

    def train_epoch(self, epoch: int) -> float:
        self.model.train()
        running_loss = 0.0
        num_batches = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch:02d} [Train]", leave=False)
        for batch in pbar:
            images = batch["image"].to(self.device)
            point_labels = batch["point_labels"].to(self.device)

            self.optimizer.zero_grad()
            logits = self.model(images)
            loss = self.criterion(logits, point_labels)

            loss.backward()
            self.optimizer.step()

            loss_val = loss.item()
            running_loss += loss_val
            num_batches += 1
            pbar.set_postfix({"loss": f"{loss_val:.4f}"})

        if self.scheduler is not None:
            self.scheduler.step()

        return running_loss / max(num_batches, 1)

    @torch.no_grad()
    def validate(self, epoch: int) -> Dict[str, Any]:
        self.model.eval()
        self.evaluator.reset()
        running_val_loss = 0.0
        num_batches = 0

        pbar = tqdm(self.val_loader, desc=f"Epoch {epoch:02d} [Val]", leave=False)
        for batch in pbar:
            images = batch["image"].to(self.device)
            point_labels = batch["point_labels"].to(self.device)
            full_mask = batch["full_mask"].to(self.device)

            logits = self.model(images)
            loss = self.criterion(logits, point_labels)
            running_val_loss += loss.item()
            num_batches += 1

            # Evaluate predictions against dense FULL GROUND TRUTH
            preds = torch.argmax(logits, dim=1)
            self.evaluator.update(y_pred=preds, y_true=full_mask)

        metrics = self.evaluator.compute()
        metrics["val_loss"] = running_val_loss / max(num_batches, 1)
        return metrics

    def train(self, num_epochs: int) -> Dict[str, Any]:
        print(f"Training started on device: {self.device}")
        print(f"Total Epochs: {num_epochs} | Output Dir: {self.output_dir}\n")

        for epoch in range(1, num_epochs + 1):
            t0 = time.time()
            train_loss = self.train_epoch(epoch)
            val_metrics = self.validate(epoch)
            elapsed = time.time() - t0

            val_loss = val_metrics["val_loss"]
            val_mIoU = val_metrics["mIoU"]
            val_acc = val_metrics["pixel_accuracy"]
            val_f1 = val_metrics["macro_f1"]

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["val_mIoU"].append(val_mIoU)
            self.history["val_pixel_acc"].append(val_acc)
            self.history["val_f1"].append(val_f1)
            self.history["per_class_iou"].append(val_metrics["per_class_iou"])

            # Checkpoint saving
            is_best = val_mIoU > self.best_mIoU
            if is_best:
                self.best_mIoU = val_mIoU
                best_path = os.path.join(self.output_dir, "best_model.pth")
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": self.model.state_dict(),
                        "optimizer_state_dict": self.optimizer.state_dict(),
                        "best_mIoU": self.best_mIoU,
                        "metrics": val_metrics,
                    },
                    best_path,
                )

            # Periodic latest checkpoint
            latest_path = os.path.join(self.output_dir, "latest_model.pth")
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": self.model.state_dict(),
                    "best_mIoU": self.best_mIoU,
                },
                latest_path,
            )

            marker = " *" if is_best else ""
            print(
                f"Epoch [{epoch:02d}/{num_epochs:02d}] ({elapsed:.1f}s) | "
                f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                f"Val mIoU: {val_mIoU:.4f} | Val Pixel Acc: {val_acc:.4f} | "
                f"Val F1: {val_f1:.4f}{marker}"
            )

        print(f"\nTraining completed! Best Val mIoU: {self.best_mIoU:.4f}")
        return self.history
