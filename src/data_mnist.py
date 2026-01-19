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

    # Flatten to 784
    X_train = tr_img.reshape(tr_img.shape[0], -1).astype(np.float32)
    X_test = te_img.reshape(te_img.shape[0], -1).astype(np.float32)

    if normalize:
        X_train /= 255.0
        X_test /= 255.0

    y_train = tr_lab.astype(np.int64)
    y_test = te_lab.astype(np.int64)

    Y_train_oh = one_hot(y_train, 10)
    Y_test_oh = one_hot(y_test, 10)

    return X_train, y_train, Y_train_oh, X_test, y_test, Y_test_oh

if __name__ == "__main__":
    X_train, y_train, Y_train_oh, X_test, y_test, Y_test_oh = load_mnist()
    print("X_train", X_train.shape, X_train.dtype)
    print("y_train", y_train.shape, y_train.dtype, "min/max", y_train.min(), y_train.max())
    print("Y_train_oh", Y_train_oh.shape, Y_train_oh.dtype)
    print("X_test", X_test.shape, X_test.dtype)
