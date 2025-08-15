"""
Data Loading and Preprocessing for FER 2013 Dataset
Handles dataset loading, preprocessing, and augmentation.
"""

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import transforms, datasets
from pathlib import Path


def _build_transforms():
    """Return training and evaluation transforms."""
    train_transform = transforms.Compose([
        transforms.Grayscale(),
        transforms.Resize((48, 48)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    eval_transform = transforms.Compose([
        transforms.Grayscale(),
        transforms.Resize((48, 48)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    return train_transform, eval_transform


def _load_image_folders(dataset_path):
    """Load FER2013 datasets arranged in train/test subfolders."""
    dataset_path = Path(dataset_path)
    train_dir = dataset_path / "train"
    test_dir = dataset_path / "test"

    if not train_dir.exists() or not test_dir.exists():
        raise FileNotFoundError(
            "Expected 'train' and 'test' directories in FER2013 dataset download. "
            f"Got contents: {list(dataset_path.iterdir())}"
        )

    train_transform, eval_transform = _build_transforms()

    full_train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
    test_dataset = datasets.ImageFolder(test_dir, transform=eval_transform)

    # Split train into train/val (90/10 split)
    val_size = max(1, int(0.1 * len(full_train_dataset)))
    train_size = len(full_train_dataset) - val_size
    train_dataset, val_dataset = random_split(
        full_train_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    # Validation must use evaluation transforms (no augmentation)
    val_dataset.dataset.transform = eval_transform

    return train_dataset, val_dataset, test_dataset


def get_data_loaders(dataset_path, batch_size=64, num_workers=4):
    """
    Create data loaders for training, validation, and testing.

    Args:
        dataset_path (str): Path to the dataset directory downloaded via KaggleHub
        batch_size (int): Batch size for training
        num_workers (int): Number of worker processes for data loading

    Returns:
        tuple: (train_loader, val_loader, test_loader)
    """
    train_dataset, val_dataset, test_dataset = _load_image_folders(dataset_path)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader, test_loader

