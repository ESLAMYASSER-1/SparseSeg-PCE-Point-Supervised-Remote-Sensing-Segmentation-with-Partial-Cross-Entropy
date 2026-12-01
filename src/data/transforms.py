import random
import torch
import torchvision.transforms.functional as TF
from typing import Tuple, Optional


class DualCompose:
    """Applies a sequence of dual transforms to both image and mask."""

    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(
        self, image: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        for t in self.transforms:
            image, mask = t(image, mask)
        return image, mask


class DualRandomHorizontalFlip:
    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(
        self, image: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if random.random() < self.p:
            image = TF.hflip(image)
            mask = TF.hflip(mask)
        return image, mask


class DualRandomVerticalFlip:
    """Satellite and aerial imagery have rotational symmetry."""

    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(
        self, image: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if random.random() < self.p:
            image = TF.vflip(image)
            mask = TF.vflip(mask)
        return image, mask


class DualRandomRotate90:
    """Randomly rotate by 0, 90, 180, or 270 degrees."""

    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(
        self, image: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if random.random() < self.p:
            k = random.choice([1, 2, 3])
            # Use torch.rot90 along spatial dimensions (-2, -1)
            image = torch.rot90(image, k, dims=[-2, -1])
            mask = torch.rot90(mask, k, dims=[-2, -1])
        return image, mask


class ImageNetNormalize:
    """Normalizes image tensor [C, H, W] in [0, 1] using standard ImageNet mean and std."""

    def __init__(
        self,
        mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
    ):
        self.mean = mean
        self.std = std

    def __call__(
        self, image: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        image = TF.normalize(image, mean=self.mean, std=self.std)
        return image, mask


def get_transforms(split: str = "train") -> DualCompose:
    """Returns suitable transforms for train or validation/test."""
    if split == "train":
        return DualCompose([
            DualRandomHorizontalFlip(p=0.5),
            DualRandomVerticalFlip(p=0.5),
            DualRandomRotate90(p=0.5),
            ImageNetNormalize(),
        ])
    else:
        return DualCompose([
            ImageNetNormalize(),
        ])
