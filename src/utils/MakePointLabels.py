import torch
from typing import Optional, Union, List


def make_point_labels(
    full_mask: torch.Tensor,
    strategy: str = "points_per_class",
    points_per_class: int = 1,
    fraction: float = 0.01,
    total_points: int = 20,
    ignore_index: int = -1,
    void_labels: Optional[Union[int, List[int]]] = None,
    seed: Optional[int] = None,
) -> torch.Tensor:
    """
    Simulates sparse point annotations from full dense segmentation ground-truth masks.

    Supported Strategies:
        - 'points_per_class': (Default / Recommended) Samples K points for each class present
          in the image. Accurately simulates a human annotator tagging instances/regions of each class,
          preventing dominant background classes from starving rare land-cover classes.
        - 'fraction': Randomly samples a fraction (e.g. 0.01 = 1%) of valid (non-ignore) pixels.
        - 'points_per_image': Samples a fixed budget of N points randomly across valid pixels.

    Args:
        full_mask: Tensor of shape [B, H, W] containing ground-truth class indices.
        strategy: 'points_per_class', 'fraction', or 'points_per_image'.
        points_per_class: Number of points to sample per class present (for 'points_per_class').
        fraction: Fraction of valid pixels to sample (for 'fraction').
        total_points: Total number of points to sample per image (for 'points_per_image').
        ignore_index: Index used to denote unlabeled points in the output (default: -1).
        void_labels: Ground-truth label indices that should never be sampled (e.g. 255 or boundary).
        seed: Optional random seed for reproducible sampling.

    Returns:
        points: Tensor of shape [B, H, W] with ignore_index for all unannotated pixels,
                and true class indices at the sampled point locations.
    """
    device = full_mask.device
    B, H, W = full_mask.shape

    points = torch.full_like(full_mask, ignore_index)

    # Determine void values to never sample from
    void_set = {ignore_index}
    if void_labels is not None:
        if isinstance(void_labels, int):
            void_set.add(void_labels)
        else:
            void_set.update(void_labels)

    generator = None
    if seed is not None:
        generator = torch.Generator(device=device)
        generator.manual_seed(seed)

    for b in range(B):
        mask_b = full_mask[b]

        # Valid pixels are those not in void_set
        valid_mask = torch.ones((H, W), dtype=torch.bool, device=device)
        for v in void_set:
            valid_mask &= (mask_b != v)

        if not valid_mask.any():
            continue

        if strategy == "points_per_class":
            unique_classes = torch.unique(mask_b[valid_mask])
            for c in unique_classes:
                class_coords = torch.nonzero((mask_b == c) & valid_mask, as_tuple=False)
                num_avail = class_coords.shape[0]
                if num_avail == 0:
                    continue
                k = min(points_per_class, num_avail)
                if generator is not None:
                    perm = torch.randperm(num_avail, generator=generator, device=device)[:k]
                else:
                    perm = torch.randperm(num_avail, device=device)[:k]
                selected = class_coords[perm]
                points[b, selected[:, 0], selected[:, 1]] = c

        elif strategy == "fraction":
            valid_coords = torch.nonzero(valid_mask, as_tuple=False)
            num_valid = valid_coords.shape[0]
            n = max(1, int(round(num_valid * fraction)))
            n = min(n, num_valid)
            if generator is not None:
                perm = torch.randperm(num_valid, generator=generator, device=device)[:n]
            else:
                perm = torch.randperm(num_valid, device=device)[:n]
            selected = valid_coords[perm]
            points[b, selected[:, 0], selected[:, 1]] = mask_b[selected[:, 0], selected[:, 1]]

        elif strategy == "points_per_image":
            valid_coords = torch.nonzero(valid_mask, as_tuple=False)
            num_valid = valid_coords.shape[0]
            n = min(total_points, num_valid)
            if generator is not None:
                perm = torch.randperm(num_valid, generator=generator, device=device)[:n]
            else:
                perm = torch.randperm(num_valid, device=device)[:n]
            selected = valid_coords[perm]
            points[b, selected[:, 0], selected[:, 1]] = mask_b[selected[:, 0], selected[:, 1]]

        else:
            raise ValueError(
                f"Unknown strategy '{strategy}'. Use 'points_per_class', 'fraction', or 'points_per_image'."
            )

    return points