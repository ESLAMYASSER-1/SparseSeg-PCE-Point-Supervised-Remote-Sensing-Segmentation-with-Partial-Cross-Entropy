import os
import numpy as np
from PIL import Image
from typing import Tuple


def generate_synthetic_remote_sensing_tile(
    tile_size: int = 256,
    num_classes: int = 5,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generates a realistic multi-class remote sensing satellite/aerial tile:
    Classes:
        0: Background / Bare Soil (Earth/Brown tone)
        1: Building / Urban Structure (Gray / Concrete tone)
        2: Road / Network (Dark asphalt tone)
        3: Vegetation / Canopy (Forest green tone)
        4: Water Body (Deep blue tone)

    Returns:
        image: RGB uint8 array [tile_size, tile_size, 3]
        mask: Grayscale class index array [tile_size, tile_size]
    """
    rng = np.random.RandomState(seed)

    # Base mask: 0 (Bare Soil / Background)
    mask = np.zeros((tile_size, tile_size), dtype=np.uint8)

    # 1. Vegetation patches (smooth continuous regions using low-frequency noise)
    grid_y, grid_x = np.mgrid[:tile_size, :tile_size]
    veg_field = np.zeros((tile_size, tile_size))
    for scale in [32, 64]:
        kx, ky = rng.uniform(0.02, 0.05, 2)
        phase_x, phase_y = rng.uniform(0, 2 * np.pi, 2)
        veg_field += np.sin(grid_x * kx + phase_x) * np.cos(grid_y * ky + phase_y)
    mask[veg_field > 0.4] = 3

    # 2. Water body (curved river or lake)
    if rng.rand() > 0.3:
        river_center_x = rng.randint(40, tile_size - 40)
        slope = rng.uniform(-0.4, 0.4)
        curve_amp = rng.uniform(15, 30)
        curve_freq = rng.uniform(0.015, 0.03)
        river_path = river_center_x + slope * grid_y + curve_amp * np.sin(grid_y * curve_freq)
        river_width = rng.randint(12, 24)
        water_mask = np.abs(grid_x - river_path) < river_width
        mask[water_mask] = 4

    # 3. Roads (straight or orthogonal linear networks)
    num_roads = rng.randint(1, 3)
    for _ in range(num_roads):
        if rng.rand() > 0.5:
            # Horizontal road
            ry = rng.randint(30, tile_size - 30)
            road_mask = (grid_y >= ry - 3) & (grid_y <= ry + 3)
        else:
            # Vertical road
            rx = rng.randint(30, tile_size - 30)
            road_mask = (grid_x >= rx - 3) & (grid_x <= rx + 3)
        mask[road_mask] = 2

    # 4. Buildings (clustered rectangular polygons)
    num_clusters = rng.randint(2, 5)
    for _ in range(num_clusters):
        cx, cy = rng.randint(30, tile_size - 30, 2)
        for _ in range(rng.randint(2, 6)):
            bx = np.clip(cx + rng.randint(-30, 30), 5, tile_size - 35)
            by = np.clip(cy + rng.randint(-30, 30), 5, tile_size - 35)
            bw, bh = rng.randint(10, 25, 2)
            # Avoid placing building in water
            if not np.any(mask[by : by + bh, bx : bx + bw] == 4):
                mask[by : by + bh, bx : bx + bw] = 1

    # Render realistic synthetic RGB image matching class color characteristics + spectral noise
    image = np.zeros((tile_size, tile_size, 3), dtype=np.float32)

    # Class 0: Bare soil (Brown/Tan)
    image[mask == 0] = [170, 150, 120]
    # Class 1: Building (Light gray/white roof)
    image[mask == 1] = [210, 210, 215]
    # Class 2: Road (Dark asphalt)
    image[mask == 2] = [80, 80, 85]
    # Class 3: Vegetation (Lush green)
    image[mask == 3] = [45, 120, 50]
    # Class 4: Water (Deep blue/cyan)
    image[mask == 4] = [35, 75, 130]

    # Add realistic texture and sensor noise
    noise = rng.normal(0, 12, image.shape)
    image = np.clip(image + noise, 0, 255).astype(np.uint8)

    return image, mask


def prepare_benchmark_dataset(
    output_dir: str = "data/remote_sensing_benchmark",
    num_train: int = 60,
    num_val: int = 20,
    tile_size: int = 256,
    seed: int = 12345,
):
    """
    Creates and saves a remote sensing land-cover benchmark dataset.
    Generates training and validation sets partitioned into images/ and masks/.
    """
    splits = {
        "train": (num_train, seed),
        "val": (num_val, seed + 999),
    }

    print(f"Creating remote sensing benchmark dataset at '{output_dir}'...")

    for split_name, (n_samples, split_seed) in splits.items():
        img_dir = os.path.join(output_dir, split_name, "images")
        mask_dir = os.path.join(output_dir, split_name, "masks")
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(mask_dir, exist_ok=True)

        for i in range(n_samples):
            img, mask = generate_synthetic_remote_sensing_tile(
                tile_size=tile_size,
                num_classes=5,
                seed=split_seed + i,
            )
            base_name = f"tile_{i:04d}.png"
            Image.fromarray(img).save(os.path.join(img_dir, base_name))
            Image.fromarray(mask).save(os.path.join(mask_dir, base_name))

    print(f"Dataset successfully created with {num_train} train and {num_val} val tiles.")
    return output_dir
