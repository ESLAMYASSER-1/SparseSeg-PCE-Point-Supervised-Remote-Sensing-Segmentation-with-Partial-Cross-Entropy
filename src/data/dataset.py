import os
import glob
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
from typing import Optional, Callable, Dict, Any, List

from ..utils.MakePointLabels import make_point_labels


class RemoteSensingDataset(Dataset):
    """
    General Remote Sensing Segmentation Dataset.
    Loads satellite/aerial RGB imagery and corresponding dense masks,
    and dynamically or deterministically generates sparse simulated point annotations.

    Compatible with standard remote sensing benchmarks (e.g. LoveDA, LandCover.ai,
    Massachusetts, ISPRS Potsdam/Vaihingen, or custom image/mask folders).

    Args:
        images_dir: Path to image directory (e.g. data/train/images)
        masks_dir: Path to mask directory (e.g. data/train/masks)
        transform: Callable dual transform for (image, mask)
        point_strategy: 'points_per_class', 'fraction', or 'points_per_image'
        points_per_class: K points per class if strategy='points_per_class'
        fraction: Fraction of pixels if strategy='fraction'
        total_points: Total points if strategy='points_per_image'
        ignore_index: Value representing unlabeled points (default: -1)
        void_labels: Ground-truth class values to treat as void/ignore (e.g. 255)
        seed: Seed for deterministic point simulation
    """

    def __init__(
        self,
        images_dir: str,
        masks_dir: str,
        transform: Optional[Callable] = None,
        point_strategy: str = "points_per_class",
        points_per_class: int = 1,
        fraction: float = 0.01,
        total_points: int = 20,
        ignore_index: int = -1,
        void_labels: Optional[List[int]] = None,
        seed: Optional[int] = 42,
    ):
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.transform = transform
        self.point_strategy = point_strategy
        self.points_per_class = points_per_class
        self.fraction = fraction
        self.total_points = total_points
        self.ignore_index = ignore_index
        self.void_labels = void_labels or [255]
        self.seed = seed

        # Collect and match image and mask file paths
        supported_exts = ("*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff")
        image_paths = []
        for ext in supported_exts:
            image_paths.extend(glob.glob(os.path.join(images_dir, ext)))
            image_paths.extend(glob.glob(os.path.join(images_dir, ext.upper())))

        image_paths = sorted(list(set(image_paths)))
        if len(image_paths) == 0:
            raise FileNotFoundError(f"No image files found in '{images_dir}'")

        self.samples = []
        for img_path in image_paths:
            base_name = os.path.splitext(os.path.basename(img_path))[0]
            # Try finding mask with matching basename
            mask_path = None
            for ext in [".png", ".tif", ".tiff", ".jpg"]:
                cand = os.path.join(masks_dir, base_name + ext)
                if os.path.exists(cand):
                    mask_path = cand
                    break

            if mask_path is not None:
                self.samples.append((img_path, mask_path))

        if len(self.samples) == 0:
            raise FileNotFoundError(
                f"No matching masks found in '{masks_dir}' for images in '{images_dir}'"
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        img_path, mask_path = self.samples[idx]

        # Load image (RGB) and mask (Grayscale index)
        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path)

        # Convert to tensors
        img_np = np.array(image, dtype=np.float32) / 255.0  # [H, W, 3] in [0, 1]
        mask_np = np.array(mask, dtype=np.int64)            # [H, W]

        img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).float()  # [3, H, W]
        mask_tensor = torch.from_numpy(mask_np).long()                   # [H, W]

        # Apply dual transforms
        if self.transform is not None:
            img_tensor, mask_tensor = self.transform(img_tensor, mask_tensor)

        # Generate simulated point labels
        # Use idx-based seed for strict reproducibility across epochs if seed is set
        sample_seed = (self.seed + idx * 10007) if self.seed is not None else None

        # make_point_labels expects [B, H, W]
        full_mask_b = mask_tensor.unsqueeze(0)
        points_b = make_point_labels(
            full_mask_b,
            strategy=self.point_strategy,
            points_per_class=self.points_per_class,
            fraction=self.fraction,
            total_points=self.total_points,
            ignore_index=self.ignore_index,
            void_labels=self.void_labels,
            seed=sample_seed,
        )
        point_labels = points_b.squeeze(0)  # [H, W]

        return {
            "image": img_tensor,
            "point_labels": point_labels,
            "full_mask": mask_tensor,
            "image_path": img_path,
        }
