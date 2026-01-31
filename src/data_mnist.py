import gzip
import struct
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np

FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}

def _get_paths(data_dir: Path) -> dict:
    data_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for k, fname in FILES.items():
        path = data_dir / fname
        paths[k] = path
    return paths

def _read_idx_images_gz(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        assert magic == 2051, f"Bad magic for images: {magic}"
        data = np.frombuffer(f.read(), dtype=np.uint8)
    images = data.reshape(n, rows, cols)
    return images

def _read_idx_labels_gz(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        assert magic == 2049, f"Bad magic for labels: {magic}"
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.reshape(n)

def one_hot(y: np.ndarray, num_classes: int = 10) -> np.ndarray:
    oh = np.zeros((y.shape[0], num_classes), dtype=np.float32)
    oh[np.arange(y.shape[0]), y.astype(np.int64)] = 1.0
    return oh

def load_mnist(data_dir: str = "data", normalize: bool = True):
    data_dir = Path(data_dir)
    p = _get_paths(data_dir)

    tr_img = _read_idx_images_gz(p["train_images"])
    tr_lab = _read_idx_labels_gz(p["train_labels"])
    te_img = _read_idx_images_gz(p["test_images"])
    te_lab = _read_idx_labels_gz(p["test_labels"])

    # reshape to flat layer
    X_train = tr_img.reshape(tr_img.shape[0], -1).astype(np.float32)
    X_test = te_img.reshape(te_img.shape[0], -1).astype(np.float32)

    if normalize:
        mean = X_train.mean(axis=0, keepdims=True)

        # need to add 1e-8 to avoid std=0 if data in X_train are the same
        std = X_train.std(axis=0, keepdims=True) + 1e-8

        X_train = (X_train - mean) / std
        X_test = (X_test - mean) / std

    # two-classification problem
    y_train = (tr_lab >= 5).astype(np.float32)
    y_test = (te_lab >= 5).astype(np.float32)

    # add bias
    X_train = np.concatenate(
        [X_train, np.ones((X_train.shape[0], 1), dtype=np.float32)],
        axis=1
    )
    X_test = np.concatenate(
        [X_test, np.ones((X_test.shape[0], 1), dtype=np.float32)],
        axis=1
    )

    return X_train, y_train, X_test, y_test

if __name__ == "__main__":
    X_train, y_train, X_test, y_test = load_mnist()

    print("X_train:", X_train.shape, X_train.mean(), X_train.std())
    print("y_train:", y_train.shape, np.unique(y_train))
    print("X_test :", X_test.shape)
