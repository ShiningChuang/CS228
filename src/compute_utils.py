import numpy as np

# get acc
def accuracy_from_scores(scores: np.ndarray, y: np.ndarray) -> float:
    pred = (scores > 0.5).astype(np.float32)
    return float((pred == y).mean())

# SDG: generate minibatch
def minibatch_indices(n: int, batch_size: int, rng: np.random.Generator):
    idx = np.arange(n)
    rng.shuffle(idx)
    for start in range(0, n, batch_size):
        yield idx[start:start + batch_size]

# Xavier initialization
def init_xavier_w_v(k: int, d: int, rng: np.random.Generator):
    W = rng.normal(0.0, np.sqrt(1.0 / d), size=(k, d)).astype(np.float32)
    v = rng.normal(0.0, np.sqrt(1.0 / k), size=(k,)).astype(np.float32)
    return W, v

def init_xavier_v(k: int, rng: np.random.Generator):
    v = rng.normal(0.0, np.sqrt(1.0 / k), size=(k,)).astype(np.float32)
    return v

# def sigmoid(x: np.ndarray) -> np.ndarray:
#     x = x.astype(np.float32)
#     out = np.empty_like(x)
#     pos = x >= 0
#     neg = ~pos
#     out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
#     ex = np.exp(x[neg])
#     out[neg] = ex / (1.0 + ex)
#     return out

# σ(x) = 1/(1+e −x)
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

# H=XWT, A=ReLU(H), f=Av
def forward(X: np.ndarray, W: np.ndarray, v: np.ndarray):
    # X: (B,d), W: (k,d), v: (k,)
    H = X @ W.T                  # (B,k)
    A = np.maximum(H, 0.0)       # ReLU
    f = A @ v                    # (B,)
    return H, A, f