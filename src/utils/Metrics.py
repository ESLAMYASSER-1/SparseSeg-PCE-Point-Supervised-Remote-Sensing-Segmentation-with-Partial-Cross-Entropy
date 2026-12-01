import torch
import numpy as np
from typing import Dict, List, Optional, Union


class SegmentationEvaluator:
    """
    Evaluator for semantic segmentation.
    Accumulates a confusion matrix across batches and computes:
        - mIoU (Mean Intersection over Union)
        - Per-Class IoU
        - Overall Pixel Accuracy
        - Macro Precision, Recall, and F1 Score
    """

    def __init__(
        self,
        num_classes: int,
        ignore_index: int = -1,
        class_names: Optional[List[str]] = None,
    ):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.class_names = (
            class_names
            if class_names is not None
            else [f"Class_{i}" for i in range(num_classes)]
        )
        self.reset()

    def reset(self):
        """Reset the internal confusion matrix."""
        self.confusion_matrix = np.zeros(
            (self.num_classes, self.num_classes), dtype=np.int64
        )

    def update(
        self,
        y_pred: Union[torch.Tensor, np.ndarray],
        y_true: Union[torch.Tensor, np.ndarray],
    ):
        """
        Updates confusion matrix with predictions and ground truth.

        Args:
            y_pred: Predictions, either class indices [B, H, W] or logits [B, C, H, W]
            y_true: Ground-truth dense class labels [B, H, W]
        """
        if isinstance(y_pred, torch.Tensor):
            if y_pred.ndim == 4:  # Logits [B, C, H, W]
                y_pred = torch.argmax(y_pred, dim=1)
            y_pred = y_pred.detach().cpu().numpy()

        if isinstance(y_true, torch.Tensor):
            y_true = y_true.detach().cpu().numpy()

        y_pred_flat = y_pred.ravel()
        y_true_flat = y_true.ravel()

        # Filter out pixels with ignore_index or out-of-range labels
        valid = (
            (y_true_flat != self.ignore_index)
            & (y_true_flat >= 0)
            & (y_true_flat < self.num_classes)
            & (y_pred_flat >= 0)
            & (y_pred_flat < self.num_classes)
        )

        y_true_valid = y_true_flat[valid]
        y_pred_valid = y_pred_flat[valid]

        np.add.at(self.confusion_matrix, (y_true_valid, y_pred_valid), 1)

    def compute(self) -> Dict[str, Union[float, Dict[str, float]]]:
        """
        Computes segmentation metrics from the accumulated confusion matrix.
        Returns a dictionary with mIoU, overall accuracy, per-class metrics, etc.
        """
        cm = self.confusion_matrix
        tp = np.diag(cm).astype(np.float64)
        fp = cm.sum(axis=0) - tp
        fn = cm.sum(axis=1) - tp

        denom = tp + fp + fn
        present_mask = denom > 0

        # Class IoU
        per_class_iou = np.zeros(self.num_classes, dtype=np.float64)
        per_class_iou[present_mask] = tp[present_mask] / denom[present_mask]

        # Precision & Recall
        prec_denom = tp + fp
        valid_prec = prec_denom > 0
        per_class_precision = np.zeros(self.num_classes, dtype=np.float64)
        per_class_precision[valid_prec] = tp[valid_prec] / prec_denom[valid_prec]

        rec_denom = tp + fn
        valid_rec = rec_denom > 0
        per_class_recall = np.zeros(self.num_classes, dtype=np.float64)
        per_class_recall[valid_rec] = tp[valid_rec] / rec_denom[valid_rec]

        # F1
        f1_denom = per_class_precision + per_class_recall
        valid_f1 = f1_denom > 0
        per_class_f1 = np.zeros(self.num_classes, dtype=np.float64)
        per_class_f1[valid_f1] = (
            2 * per_class_precision[valid_f1] * per_class_recall[valid_f1]
        ) / f1_denom[valid_f1]

        # Aggregate metrics (only average over classes actually present in GT)
        if present_mask.any():
            m_iou = float(np.mean(per_class_iou[present_mask]))
            macro_prec = float(np.mean(per_class_precision[present_mask]))
            macro_rec = float(np.mean(per_class_recall[present_mask]))
            macro_f1 = float(np.mean(per_class_f1[present_mask]))
        else:
            m_iou, macro_prec, macro_rec, macro_f1 = 0.0, 0.0, 0.0, 0.0

        total_pixels = cm.sum()
        pixel_acc = float(tp.sum() / total_pixels) if total_pixels > 0 else 0.0

        per_class_iou_dict = {
            self.class_names[i]: float(per_class_iou[i])
            for i in range(self.num_classes)
        }

        return {
            "mIoU": m_iou,
            "pixel_accuracy": pixel_acc,
            "macro_precision": macro_prec,
            "macro_recall": macro_rec,
            "macro_f1": macro_f1,
            "per_class_iou": per_class_iou_dict,
        }


def segmentation_metrics(
    y_true: Union[torch.Tensor, np.ndarray],
    y_pred: Union[torch.Tensor, np.ndarray],
    num_classes: int,
    ignore_index: int = -1,
) -> Dict[str, Union[float, Dict[str, float]]]:
    """
    Convenience function to compute segmentation metrics for a single batch or array.
    """
    evaluator = SegmentationEvaluator(num_classes=num_classes, ignore_index=ignore_index)
    evaluator.update(y_pred=y_pred, y_true=y_true)
    return evaluator.compute()
