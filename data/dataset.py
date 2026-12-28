"""
Dataset module for loading and preprocessing images for SemCom training & evaluation.
Supports custom directories, VOC2012 layout, and synthetic benchmark generators.
"""

import os
import glob
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from data.sample_generator import generate_benchmark_dataset


class SemComDataset(Dataset):
    """
    Dataset loader for Semantic Communication image transmission.
    Loads RGB images, resizes to 256x256, and scales to [0, 1].
    """
    def __init__(self, data_dir: str, image_size: int = 256, is_train: bool = True):
        self.data_dir = data_dir
        self.image_size = image_size
        self.is_train = is_train

        # Supported image extensions
        patterns = ["*.png", "*.jpg", "*.jpeg", "*.bmp"]
        self.image_paths = []
        for p in patterns:
            self.image_paths.extend(glob.glob(os.path.join(data_dir, p)))
            self.image_paths.extend(glob.glob(os.path.join(data_dir, "**", p), recursive=True))

        self.image_paths = sorted(list(set(self.image_paths)))

        # If empty, download authentic real open-source benchmark dataset
        if len(self.image_paths) == 0:
            from data.download_real_dataset import download_real_dataset
            print(f"No images found in {data_dir}. Downloading real open-source dataset...")
            try:
                self.image_paths = download_real_dataset(data_dir)
            except Exception as e:
                print(f"Network download failed ({e}), falling back to local generator...")
                self.image_paths = generate_benchmark_dataset(data_dir, num_samples=24)

        # Transforms
        if self.is_train:
            self.transform = T.Compose([
                T.Resize((image_size, image_size)),
                T.RandomHorizontalFlip(p=0.5),
                T.ToTensor(),
            ])
        else:
            self.transform = T.Compose([
                T.Resize((image_size, image_size)),
                T.ToTensor(),
            ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        path = self.image_paths[idx]
        img = Image.open(path).convert("RGB")
        tensor = self.transform(img)
        return tensor, path


def get_dataloader(
    data_dir: str,
    batch_size: int = 4,
    image_size: int = 256,
    is_train: bool = True,
    num_workers: int = 0
) -> DataLoader:
    """Helper to create PyTorch DataLoader."""
    dataset = SemComDataset(data_dir=data_dir, image_size=image_size, is_train=is_train)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_train,
        num_workers=num_workers,
        drop_last=is_train and len(dataset) > batch_size
    )
    return loader
