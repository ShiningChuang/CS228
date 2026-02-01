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

def load_mnist_raw(data_dir: str = "data", normalize: bool = True):
    data_dir = Path(data_dir)
    p = _get_paths(data_dir)

    tr_img = _read_idx_images_gz(p["train_images"])
    tr_lab = _read_idx_labels_gz(p["train_labels"])
    te_img = _read_idx_images_gz(p["test_images"])
    te_lab = _read_idx_labels_gz(p["test_labels"])

    # (60000, 784)
    X_train = tr_img.reshape(tr_img.shape[0], -1).astype(np.float32)
    # (10000, 784)
    X_test  = te_img.reshape(te_img.shape[0], -1).astype(np.float32)
 
    if normalize:
        mean = X_train.mean(axis=0, keepdims=True)
        std = X_train.std(axis=0, keepdims=True) + 1e-8
        X_train = (X_train - mean) / std
        X_test  = (X_test  - mean) / std

    # (60000,)
    y_train = tr_lab.astype(np.int64)
    # (10000,)
    y_test  = te_lab.astype(np.int64)
    return X_train, y_train, X_test, y_test


# train with 10,000 examples (1,000 example from each class)
def select_10000(X: np.ndarray, y: np.ndarray, per_class: int = 1000, seed: int = 0):
    rng = np.random.default_rng(seed)
    idxs = []
    for c in range(10):
        c_idx = np.where(y == c)[0]

        # more random
        rng.shuffle(c_idx)

        idxs.append(c_idx[:per_class])
    idxs = np.concatenate(idxs)
    rng.shuffle(idxs)
    return X[idxs], y[idxs], idxs

# Pick 45% of the training examples at random. Assign their labels at random to another value from 0 to 9.
# Thus 55% of the training examples remain correct and 45% will have incorrect labels.
def apply_label_noise(y: np.ndarray, frac: float = 0.45, seed: int = 0):
    rng = np.random.default_rng(seed)
    y_noisy = y.copy()
    n = y.shape[0]
    m = int(frac * n)

    # choose noisy data
    noisy_idx = rng.choice(n, size=m, replace=False)

    for i in noisy_idx:
        old = int(y_noisy[i])
        r = rng.integers(0, 9)

        # choose another value
        new = r if r < old else r + 1
        y_noisy[i] = new

    return y_noisy


def load_mnist(
    data_dir: str = "data",
    normalize: bool = True,
    use_10k: bool = True,
    per_class: int = 1000,
    noisy: bool = False,
    noise_frac: float = 0.45,
    seed: int = 0,
):
    X_train, y_train, X_test, y_test = load_mnist_raw(data_dir=data_dir, normalize=normalize)

    if use_10k:
        X_train, y_train, _ = select_10000(X_train, y_train, per_class=per_class, seed=seed)

    if noisy:
        y_train = apply_label_noise(y_train, frac=noise_frac, seed=seed)

    return X_train, y_train, X_test, y_test

if __name__ == "__main__":
    X_train, y_train, X_test, y_test = load_mnist()

    print("X_train:", X_train.shape, X_train.mean(), X_train.std())
    print("y_train:", y_train.shape, np.unique(y_train))
    print("X_test :", X_test.shape)
