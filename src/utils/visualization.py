import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, List, Dict, Union


# Distinct color palette for remote sensing land cover classes
RS_COLORMAP = np.array([
    [68, 1, 84],       # 0: Background / Clutter (Dark Purple)
    [59, 82, 139],     # 1: Building (Navy Blue)
    [33, 145, 140],    # 2: Road (Teal)
    [94, 201, 98],     # 3: Vegetation (Green)
    [253, 231, 37],    # 4: Water (Yellow)
    [230, 97, 1],      # 5: Bare Soil (Orange)
    [180, 180, 180],   # 6: Other / Void
], dtype=np.uint8)


def colorize_mask(mask: np.ndarray, num_classes: int = 5) -> np.ndarray:
    """Maps class indices [H, W] to an RGB image [H, W, 3]."""
    h, w = mask.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for c in range(min(num_classes, len(RS_COLORMAP))):
        rgb[mask == c] = RS_COLORMAP[c]
    # Highlight unlabeled/ignore pixels as dark gray
    rgb[mask < 0] = [30, 30, 30]
    return rgb


def overlay_points_on_image(
    image: np.ndarray,
    point_mask: np.ndarray,
    ignore_index: int = -1,
    point_radius: int = 3,
) -> np.ndarray:
    """
    Renders sampled point annotations as prominent colored dots overlaid on the original image.
    image: [H, W, 3] in [0, 1] or [0, 255]
    point_mask: [H, W] where values != ignore_index are labeled points
    """
    img_disp = np.copy(image)
    if img_disp.max() <= 1.0:
        img_disp = (img_disp * 255).astype(np.uint8)
    else:
        img_disp = img_disp.astype(np.uint8)

    h, w = point_mask.shape
    point_coords = np.argwhere(point_mask != ignore_index)

    for r, c in point_coords:
        label = point_mask[r, c]
        color = RS_COLORMAP[label % len(RS_COLORMAP)]
        # Draw small square or disk
        r_min, r_max = max(0, r - point_radius), min(h, r + point_radius + 1)
        c_min, c_max = max(0, c - point_radius), min(w, c + point_radius + 1)
        # Black border
        img_disp[r_min:r_max, c_min:c_max] = [0, 0, 0]
        # Colored center
        inner_r_min, inner_r_max = max(0, r - point_radius + 1), min(h, r + point_radius)
        inner_c_min, inner_c_max = max(0, c - point_radius + 1), min(w, c + point_radius)
        img_disp[inner_r_min:inner_r_max, inner_c_min:inner_c_max] = color

    return img_disp


def plot_point_segmentation_comparison(
    image: Union[torch.Tensor, np.ndarray],
    gt_mask: Union[torch.Tensor, np.ndarray],
    point_mask: Union[torch.Tensor, np.ndarray],
    pred_pce: Optional[Union[torch.Tensor, np.ndarray]] = None,
    pred_pfce: Optional[Union[torch.Tensor, np.ndarray]] = None,
    class_names: Optional[List[str]] = None,
    save_path: Optional[str] = None,
    title: str = "Point-Supervised Remote Sensing Segmentation",
):
    """
    Creates a comprehensive multi-panel comparison figure:
    1. Input Satellite Image
    2. Simulated Point Annotations (Overlaid on Image)
    3. Ground Truth Full Mask
    4. Prediction with Partial CE
    5. Prediction with Partial Focal CE (pfCE)
    """
    if isinstance(image, torch.Tensor):
        if image.ndim == 3 and image.shape[0] in (1, 3):  # [C, H, W]
            image = image.permute(1, 2, 0)
        image = image.detach().cpu().numpy()

    if isinstance(gt_mask, torch.Tensor):
        gt_mask = gt_mask.detach().cpu().numpy()
    if isinstance(point_mask, torch.Tensor):
        point_mask = point_mask.detach().cpu().numpy()

    # Normalize image to [0, 1] for display if normalized with ImageNet stats
    if image.min() < 0:
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        image = np.clip(image * std + mean, 0.0, 1.0)
    elif image.max() > 1.0:
        image = image / 255.0

    panels = []
    titles = []

    # 1. Original Image
    panels.append(image)
    titles.append("Original Satellite Image")

    # 2. Point Annotations Overlay
    num_points = np.sum(point_mask >= 0)
    point_overlay = overlay_points_on_image(image, point_mask, point_radius=3)
    panels.append(point_overlay)
    titles.append(f"Simulated Points (N={num_points})")

    # 3. Ground Truth Dense Mask
    panels.append(colorize_mask(gt_mask))
    titles.append("Ground Truth (Dense Mask)")

    # 4. Partial CE Prediction
    if pred_pce is not None:
        if isinstance(pred_pce, torch.Tensor):
            if pred_pce.ndim == 3:  # [C, H, W] logits
                pred_pce = torch.argmax(pred_pce, dim=0)
            pred_pce = pred_pce.detach().cpu().numpy()
        panels.append(colorize_mask(pred_pce))
        titles.append("Prediction: Partial CE")

    # 5. Partial Focal CE Prediction
    if pred_pfce is not None:
        if isinstance(pred_pfce, torch.Tensor):
            if pred_pfce.ndim == 3:
                pred_pfce = torch.argmax(pred_pfce, dim=0)
            pred_pfce = pred_pfce.detach().cpu().numpy()
        panels.append(colorize_mask(pred_pfce))
        titles.append("Prediction: Partial Focal CE (pfCE)")

    n_cols = len(panels)
    fig, axes = plt.subplots(1, n_cols, figsize=(4 * n_cols, 4.5), dpi=150)
    if n_cols == 1:
        axes = [axes]

    for ax, p, t in zip(axes, panels, titles):
        ax.imshow(p)
        ax.set_title(t, fontsize=11, fontweight="bold")
        ax.axis("off")

    plt.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight", dpi=200)

    return fig
