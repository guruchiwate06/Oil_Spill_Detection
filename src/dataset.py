"""
dataset.py
----------
PyTorch Dataset and DataLoader for SAR Oil Spill Segmentation.
"""

import os
from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class OilSpillDataset(Dataset):
    def __init__(self, images_dir: str, masks_dir: str, is_train: bool = True, augment: bool = False):
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.augment = augment and is_train

        image_files = sorted([f for f in os.listdir(images_dir) if f.endswith(".png")])
        mask_files = set(f for f in os.listdir(masks_dir) if f.endswith(".png"))
        self.filenames = [f for f in image_files if f in mask_files]

        if not self.filenames:
            raise RuntimeError(f"No matching image-mask pairs found in {images_dir} and {masks_dir}")

    def __len__(self) -> int:
        return len(self.filenames)

    def __getitem__(self, idx: int):
        filename = self.filenames[idx]
        image_np = np.array(Image.open(os.path.join(self.images_dir, filename)).convert("L"), dtype=np.float32) / 255.0
        mask_np = (np.array(Image.open(os.path.join(self.masks_dir, filename)).convert("L"), dtype=np.float32) >= 128.0).astype(np.float32)

        if self.augment:
            if np.random.rand() > 0.5:
                image_np = np.fliplr(image_np).copy()
                mask_np = np.fliplr(mask_np).copy()
            if np.random.rand() > 0.5:
                image_np = np.flipud(image_np).copy()
                mask_np = np.flipud(mask_np).copy()
            k = int(np.random.randint(0, 4))
            if k > 0:
                image_np = np.rot90(image_np, k).copy()
                mask_np = np.rot90(mask_np, k).copy()

        return torch.from_numpy(image_np).unsqueeze(0), torch.from_numpy(mask_np).unsqueeze(0)


def get_dataloaders(data_root: str, batch_size: int = 16, num_workers: int = 0, augment: bool = False):
    """Returns train and validation DataLoaders."""
    train_loader = DataLoader(
        OilSpillDataset(os.path.join(data_root, "images", "train"), os.path.join(data_root, "masks", "train"), is_train=True, augment=augment),
        batch_size=batch_size, shuffle=True, num_workers=num_workers, drop_last=True
    )
    val_loader = DataLoader(
        OilSpillDataset(os.path.join(data_root, "images", "val"), os.path.join(data_root, "masks", "val"), is_train=False),
        batch_size=batch_size, shuffle=False, num_workers=num_workers, drop_last=False
    )
    return train_loader, val_loader
