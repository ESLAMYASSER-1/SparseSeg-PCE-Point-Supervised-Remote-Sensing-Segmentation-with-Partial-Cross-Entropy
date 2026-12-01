import os
import glob
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
from typing import Optional, Callable, Dict, Any, List

from ..utils.MakePointLabels import make_point_labels


# Official OpenEarthMap 9-class schema
OPENEARTHMAP_CLASSES = [
    "Background",        # 0
    "Bareland",          # 1
    "Rangeland",         # 2
    "Developed Space",   # 3
    "Road",              # 4
    "Tree",              # 5
    "Water",             # 6
    "Agriculture Land",  # 7
    "Building",          # 8
]

OPENEARTHMAP_COLORMAP = np.array([
    [0, 0, 0],          # 0: Background (Black)
    [128, 0, 0],        # 1: Bareland (Maroon)
    [0, 255, 0],        # 2: Rangeland (Lime)
    [128, 128, 128],    # 3: Developed space (Gray)
    [255, 255, 255],    # 4: Road (White)
    [0, 128, 0],        # 5: Tree (Dark Green)
    [0, 0, 255],        # 6: Water (Blue)
    [255, 255, 0],      # 7: Agriculture land (Yellow)
    [255, 0, 0],        # 8: Building (Red)
], dtype=np.uint8)


class OpenEarthMapDataset(Dataset):
    """
    Dataset adapter for the OpenEarthMap benchmark.
    Supports OpenEarthMap directory hierarchies:
      - Option 1 (Flat):
          data/OpenEarthMap/{train,val}/images/*.{tif,png}
          data/OpenEarthMap/{train,val}/labels/*.{tif,png}
      - Option 2 (Region-based):
          data/OpenEarthMap/<region_name>/images/*.{tif,png}
          data/OpenEarthMap/<region_name>/labels/*.{tif,png}

    Args:
        root_dir: Root directory of OpenEarthMap data
        split: 'train', 'val', or 'test' (used when train/val folders exist)
        transform: Callable dual transform for (image, mask)
        point_strategy: 'points_per_class', 'fraction', or 'points_per_image'
        points_per_class: Number of points to sample per class (default: 5)
        fraction: Pixel fraction if strategy='fraction'
        ignore_index: Index for unlabeled points (default: -1)
        void_labels: Ground-truth values to ignore (e.g. 0 if background should be ignored or 255)
        seed: Seed for deterministic point simulation
    """

    def __init__(
        self,
        root_dir: str = "data/OpenEarthMap",
        split: str = "train",
        transform: Optional[Callable] = None,
        point_strategy: str = "points_per_class",
        points_per_class: int = 5,
        fraction: float = 0.01,
        total_points: int = 20,
        ignore_index: int = -1,
        void_labels: Optional[List[int]] = None,
        seed: Optional[int] = 42,
    ):
        self.root_dir = root_dir
        self.split = split
        self.transform = transform
        self.point_strategy = point_strategy
        self.points_per_class = points_per_class
        self.fraction = fraction
        self.total_points = total_points
        self.ignore_index = ignore_index
        self.void_labels = void_labels or [255]
        self.seed = seed

        self.samples = self._find_samples()
        if len(self.samples) == 0:
            raise FileNotFoundError(
                f"No matching image-label pairs found under OpenEarthMap path '{root_dir}'."
            )

    def _find_samples(self) -> List[tuple]:
        samples = []
        supported_exts = ("*.tif", "*.tiff", "*.png", "*.jpg")

        # Check if split directory exists (e.g. root/train or root/val)
        split_path = os.path.join(self.root_dir, self.split)
        search_root = split_path if os.path.exists(split_path) else self.root_dir

        # Strategy A: Standard images/ and labels/ subdirectories
        img_dir = os.path.join(search_root, "images")
        lbl_dir = os.path.join(search_root, "labels")
        if not os.path.exists(lbl_dir):
            lbl_dir = os.path.join(search_root, "masks")

        if os.path.exists(img_dir) and os.path.exists(lbl_dir):
            for ext in supported_exts:
                for img_path in glob.glob(os.path.join(img_dir, ext)):
                    base_name = os.path.splitext(os.path.basename(img_path))[0]
                    for lext in [".tif", ".png", ".tiff", ".jpg"]:
                        cand = os.path.join(lbl_dir, base_name + lext)
                        if os.path.exists(cand):
                            samples.append((img_path, cand))
                            break

        # Strategy B: Region subfolders (e.g. search_root/<region>/images/*.tif)
        if len(samples) == 0:
            for region in sorted(os.listdir(search_root)):
                r_path = os.path.join(search_root, region)
                if not os.path.isdir(r_path):
                    continue
                r_img_dir = os.path.join(r_path, "images")
                r_lbl_dir = os.path.join(r_path, "labels")
                if not os.path.exists(r_lbl_dir):
                    r_lbl_dir = os.path.join(r_path, "masks")

                if os.path.exists(r_img_dir) and os.path.exists(r_lbl_dir):
                    for ext in supported_exts:
                        for img_path in glob.glob(os.path.join(r_img_dir, ext)):
                            base_name = os.path.splitext(os.path.basename(img_path))[0]
                            for lext in [".tif", ".png", ".tiff", ".jpg"]:
                                cand = os.path.join(r_lbl_dir, base_name + lext)
                                if os.path.exists(cand):
                                    samples.append((img_path, cand))
                                    break

        # If splitting implicitly when no train/val folders exist
        if not os.path.exists(split_path) and len(samples) > 0:
            rng = np.random.RandomState(42)
            indices = rng.permutation(len(samples))
            val_split = max(1, int(len(samples) * 0.2))
            if self.split == "val":
                selected_idx = indices[:val_split]
            else:
                selected_idx = indices[val_split:]
            samples = [samples[i] for i in selected_idx]

        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        img_path, mask_path = self.samples[idx]

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path)

        img_np = np.array(image, dtype=np.float32) / 255.0
        mask_np = np.array(mask, dtype=np.int64)

        img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).float()
        mask_tensor = torch.from_numpy(mask_np).long()

        if self.transform is not None:
            img_tensor, mask_tensor = self.transform(img_tensor, mask_tensor)

        sample_seed = (self.seed + idx * 10007) if self.seed is not None else None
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
        point_labels = points_b.squeeze(0)

        return {
            "image": img_tensor,
            "point_labels": point_labels,
            "full_mask": mask_tensor,
            "image_path": img_path,
        }
