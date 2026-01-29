import numpy as np
from data_mnist import load_mnist
from plots_utils import plot_multi_curves

def sigmoid(x: np.ndarray) -> np.ndarray:
    # stable sigmoid
    x = x.astype(np.float32)
    out = np.empty_like(x)
    pos = x >= 0
    neg = ~pos
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[neg])
    out[neg] = ex / (1.0 + ex)
    return out

def acc_from_logits(logits: np.ndarray, y: np.ndarray) -> float:
    p = sigmoid(logits)
    pred = (p > 0.5).astype(np.float32)
    return float((pred == y).mean())

def minibatch_indices(n: int, batch_size: int, rng: np.random.Generator):
    idx = np.arange(n)
    rng.shuffle(idx)
    for start in range(0, n, batch_size):
        yield idx[start:start + batch_size]

def init_xavier(k: int, d: int, rng: np.random.Generator):
    W = rng.normal(0.0, np.sqrt(1.0 / d), size=(k, d)).astype(np.float32)
    v = rng.normal(0.0, np.sqrt(1.0 / k), size=(k,)).astype(np.float32)
    return W, v

def forward(X: np.ndarray, W: np.ndarray, v: np.ndarray):
    H = X @ W.T
    A = np.maximum(H, 0.0)
    f = A @ v
    return H, A, f

def train_shallow_relu_logistic(
    X_train, y_train, X_test, y_test,
    k=50,
    lr=1e-2,
    epochs=10,
    batch_size=10,
    log_every=200,
    seed=0,
):
    rng = np.random.default_rng(seed)
    n, d = X_train.shape
    W, v = init_xavier(k, d, rng)

    iters, tr_accs, te_accs = [], [], []
    t = 0
    for ep in range(epochs):
        for bidx in minibatch_indices(n, batch_size, rng):
            Xb = X_train[bidx]
            yb = y_train[bidx]

            # forward
            H, A, f = forward(Xb, W, v)      # f is logit

            # logistic loss grad on logits: g = (sigmoid(f) - y)/B
            B = Xb.shape[0]
            p = sigmoid(f)
            g = (p - yb) / B                 # (B,)

            # grad v
            grad_v = A.T @ g                 # (k,)

            # backprop into W
            dA = g[:, None] * v[None, :]               # (B,k)
            dH = dA * (H > 0).astype(np.float32)       # (B,k)
            grad_W = dH.T @ Xb                          # (k,d)

            # SGD update
            W -= lr * grad_W
            v -= lr * grad_v

            # log
            if (t % log_every) == 0:
                _, _, f_tr = forward(X_train, W, v)
                _, _, f_te = forward(X_test,  W, v)
                tr_acc = acc_from_logits(f_tr, y_train)
                te_acc = acc_from_logits(f_te, y_test)
                iters.append(t)
                tr_accs.append(tr_acc)
                te_accs.append(te_acc)
                print(f"[k={k} iter {t:6d}] train_acc={tr_acc:.4f} test_acc={te_acc:.4f}")
            t += 1

    return W, v, np.array(iters), np.array(tr_accs), np.array(te_accs)

if __name__ == "__main__":
    X_train, y_train, X_test, y_test = load_mnist(data_dir="data", normalize=True)

    for k in [5, 50, 200]:
        W, v, iters, tr_accs, te_accs = train_shallow_relu_logistic(
            X_train, y_train, X_test, y_test,
            k=k, lr=1e-2, epochs=10, batch_size=10, log_every=200, seed=0
        )

        plot_multi_curves(
            curves=[(iters, tr_accs, "train"), (iters, te_accs, "test")],
            title=f"Shallow ReLU (Logistic Loss) k={k}",
            xlabel="iteration",
            ylabel="accuracy",
            outpath=f"plot/shallow_relu_logistic_k{k}.png",
        )

        print(f"[k={k}] Final test acc:", te_accs[-1])
