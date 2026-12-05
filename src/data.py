"""Loading CIFAR-10 from the original python pickles and wrapping it in a PyTorch Dataset."""

import pickle
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]

# Per-channel mean and standard deviation of the 50,000 training images (pixel values 0-1).
# Computed in the notebook (Step 4) and copied here so the app can use them.
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


def _load_batch(path):
    with open(path, "rb") as f:
        batch = pickle.load(f, encoding="bytes")
    images = batch[b"data"].reshape(-1, 3, 32, 32)  # uint8, channels first
    labels = np.array(batch[b"labels"], dtype=np.int64)
    return images, labels


def load_cifar10(data_dir="data/cifar-10-batches-py"):
    """Return (x_train, y_train, x_test, y_test) as numpy arrays.

    Images are uint8 arrays of shape (N, 3, 32, 32); labels are int64 arrays of shape (N,).
    """
    data_dir = Path(data_dir)
    parts = [_load_batch(data_dir / f"data_batch_{i}") for i in range(1, 6)]
    x_train = np.concatenate([p[0] for p in parts])
    y_train = np.concatenate([p[1] for p in parts])
    x_test, y_test = _load_batch(data_dir / "test_batch")
    return x_train, y_train, x_test, y_test


class CIFARDataset(Dataset):
    """Holds uint8 images in memory and returns (normalized float tensor, label) pairs."""

    def __init__(self, images, labels, transform=None):
        self.images = torch.from_numpy(images)  # (N, 3, 32, 32) uint8
        self.labels = torch.from_numpy(labels)
        self.transform = transform
        self.mean = torch.tensor(MEAN).view(3, 1, 1)
        self.std = torch.tensor(STD).view(3, 1, 1)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = self.images[idx]
        if self.transform is not None:
            img = self.transform(img)  # augmentation works on the uint8 tensor
        img = img.float() / 255.0
        img = (img - self.mean) / self.std
        return img, self.labels[idx]
