import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Union, Sequence


class PartialCrossEntropyLoss(nn.Module):
    """
    Standard Partial Cross Entropy Loss.
    Evaluates cross-entropy ONLY at labeled pixel coordinates.
    All pixels with ignore_index (unlabeled/void) are excluded from the loss.
    """

    def __init__(
        self,
        ignore_index: int = -1,
        class_weights: Optional[Union[torch.Tensor, Sequence[float]]] = None,
    ):
        super().__init__()
        self.ignore_index = ignore_index

        if class_weights is not None:
            weights_tensor = torch.as_tensor(class_weights, dtype=torch.float32)
            self.register_buffer("class_weights", weights_tensor)
        else:
            self.class_weights = None

    def forward(self, logits: torch.Tensor, point_labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: Predicted logits [B, C, H, W]
            point_labels: Ground-truth point labels [B, H, W], where unlabeled pixels are ignore_index
        Returns:
            Scalar loss averaged over labeled points
        """
        if logits.ndim != 4 or point_labels.ndim != 3:
            raise ValueError(
                f"Expected logits [B, C, H, W] and point_labels [B, H, W], "
                f"got logits {tuple(logits.shape)} and labels {tuple(point_labels.shape)}"
            )

        weight = self.class_weights if self.class_weights is not None else None
        return F.cross_entropy(
            logits,
            point_labels.long(),
            weight=weight,
            ignore_index=self.ignore_index,
            reduction="mean",
        )


class PartialFocalLoss(nn.Module):
    """
    Partial Focal Cross Entropy Loss (pfCE), matching the Landvisor specification:
        pfCE = sum( Focal_loss(pre, GT) * MASK_labeled ) / sum( MASK_labeled )

    Focal loss down-weights easy, well-classified point annotations and focuses gradients
    on hard boundaries and underrepresented land-cover classes:
        FL(p_t) = - alpha_t * (1 - p_t)^gamma * log(p_t)

    Args:
        gamma: Focusing parameter (gamma=0 corresponds to standard CE, gamma=2 is standard focal)
        alpha: Optional class weights tensor or list [C]
        ignore_index: Label index denoting unannotated / void pixels (default: -1)
        reduction: 'mean' (averaged over labeled points) or 'sum'
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: Optional[Union[torch.Tensor, Sequence[float]]] = None,
        ignore_index: int = -1,
        reduction: str = "mean",
    ):
        super().__init__()
        self.gamma = float(gamma)
        self.ignore_index = ignore_index
        self.reduction = reduction

        if alpha is not None:
            alpha_tensor = torch.as_tensor(alpha, dtype=torch.float32)
            self.register_buffer("alpha", alpha_tensor)
        else:
            self.alpha = None

    def forward(self, logits: torch.Tensor, point_labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: Predicted logits of shape [B, C, H, W]
            point_labels: Sparse point ground truth [B, H, W] with ignore_index for unlabeled pixels
        Returns:
            Scalar loss
        """
        if logits.ndim != 4 or point_labels.ndim != 3:
            raise ValueError(
                f"Expected logits [B, C, H, W] and point_labels [B, H, W], "
                f"got {tuple(logits.shape)} and {tuple(point_labels.shape)}"
            )

        B, C, H, W = logits.shape
        labels = point_labels.long()

        # Identify labeled mask (MASK_labeled)
        mask_labeled = labels != self.ignore_index
        num_labeled = mask_labeled.sum()

        if num_labeled == 0:
            # If no labeled points in batch, return zero loss with grad
            return logits.sum() * 0.0

        # Flatten spatial dimensions for labeled points
        # [B, C, H, W] -> [B, H, W, C]
        logits_perm = logits.permute(0, 2, 3, 1).contiguous()
        logits_flat = logits_perm[mask_labeled]  # [N_labeled, C]
        targets_flat = labels[mask_labeled]      # [N_labeled]

        # Compute log-probabilities and probabilities safely
        log_probs = F.log_softmax(logits_flat, dim=-1)  # [N_labeled, C]
        probs = torch.exp(log_probs)

        # Gather target probabilities: p_t and log(p_t)
        target_log_probs = log_probs.gather(dim=1, index=targets_flat.unsqueeze(1)).squeeze(1)
        target_probs = probs.gather(dim=1, index=targets_flat.unsqueeze(1)).squeeze(1)

        # Modulating focal factor: (1 - p_t)^gamma
        focal_weight = torch.pow(1.0 - target_probs, self.gamma)

        # Base focal loss per labeled point
        focal_loss = -focal_weight * target_log_probs

        # Apply class weights alpha if provided
        if self.alpha is not None:
            alpha_weights = self.alpha.to(logits.device)[targets_flat]
            focal_loss = focal_loss * alpha_weights

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        else:
            return focal_loss


class PCELoss(nn.Module):
    """
    Unified Partial Loss module supporting both standard Partial CE and
    Partial Focal CE (pfCE) with a consistent interface.

    Args:
        mode: 'ce' for standard Partial Cross-Entropy, 'focal' for Partial Focal Cross-Entropy
        gamma: Focal parameter (used when mode='focal')
        class_weights: Optional class balance weights
        ignore_index: Index of unannotated pixels (default: -1)
    """

    def __init__(
        self,
        mode: str = "focal",
        gamma: float = 2.0,
        class_weights: Optional[Union[torch.Tensor, Sequence[float]]] = None,
        ignore_index: int = -1,
    ):
        super().__init__()
        self.mode = mode.lower()
        self.ignore_index = ignore_index

        if self.mode == "focal":
            self.criterion = PartialFocalLoss(
                gamma=gamma,
                alpha=class_weights,
                ignore_index=ignore_index,
            )
        elif self.mode in ("ce", "cross_entropy"):
            self.criterion = PartialCrossEntropyLoss(
                ignore_index=ignore_index,
                class_weights=class_weights,
            )
        else:
            raise ValueError(f"Unknown mode '{mode}'. Choose 'ce' or 'focal'.")

    def forward(self, logits: torch.Tensor, point_labels: torch.Tensor) -> torch.Tensor:
        return self.criterion(logits, point_labels)
