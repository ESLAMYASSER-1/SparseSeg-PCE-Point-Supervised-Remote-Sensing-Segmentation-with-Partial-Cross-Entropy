import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, Any, List, Optional
import matplotlib.pyplot as plt

from ..utils.Metrics import SegmentationEvaluator
from ..utils.visualization import plot_point_segmentation_comparison


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    data_loader: DataLoader,
    num_classes: int = 5,
    class_names: Optional[List[str]] = None,
    ignore_index: int = -1,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Evaluates a trained model against dense ground-truth masks.
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    evaluator = SegmentationEvaluator(
        num_classes=num_classes,
        ignore_index=ignore_index,
        class_names=class_names,
    )

    for batch in data_loader:
        images = batch["image"].to(device)
        full_mask = batch["full_mask"].to(device)

        logits = model(images)
        preds = torch.argmax(logits, dim=1)
        evaluator.update(y_pred=preds, y_true=full_mask)

    return evaluator.compute()


@torch.no_grad()
def save_qualitative_predictions(
    model_pce: Optional[nn.Module],
    model_pfce: Optional[nn.Module],
    data_loader: DataLoader,
    output_dir: str = "reports/figures",
    num_samples: int = 4,
    device: Optional[torch.device] = None,
):
    """
    Generates and saves visual side-by-side comparison panels for qualitative evaluation:
    Image | Point Annotations | Ground Truth | PCE Prediction | pfCE Prediction.
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(output_dir, exist_ok=True)

    if model_pce is not None:
        model_pce = model_pce.to(device).eval()
    if model_pfce is not None:
        model_pfce = model_pfce.to(device).eval()

    saved = 0
    for batch in data_loader:
        images = batch["image"].to(device)
        point_labels = batch["point_labels"]
        full_masks = batch["full_mask"]

        logits_pce = model_pce(images) if model_pce is not None else None
        logits_pfce = model_pfce(images) if model_pfce is not None else None

        for b in range(images.size(0)):
            if saved >= num_samples:
                return

            pred_pce_b = (
                torch.argmax(logits_pce[b], dim=0) if logits_pce is not None else None
            )
            pred_pfce_b = (
                torch.argmax(logits_pfce[b], dim=0) if logits_pfce is not None else None
            )

            save_path = os.path.join(output_dir, f"prediction_comparison_{saved + 1}.png")
            fig = plot_point_segmentation_comparison(
                image=images[b],
                gt_mask=full_masks[b],
                point_mask=point_labels[b],
                pred_pce=pred_pce_b,
                pred_pfce=pred_pfce_b,
                save_path=save_path,
                title=f"Sample {saved + 1}: Point-Supervised Remote Sensing Segmentation",
            )
            plt.close(fig)
            saved += 1
