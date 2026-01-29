import numpy as np
from data_mnist import load_mnist
from plots_utils import plot_multi_curves

def acc_from_scores(scores: np.ndarray, y: np.ndarray) -> float:
    pred = (scores > 0.5).astype(np.float32)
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
    # X: (B,d), W: (k,d), v: (k,)
    H = X @ W.T                  # (B,k)
    A = np.maximum(H, 0.0)       # ReLU
    f = A @ v                    # (B,)
    return H, A, f

def train_shallow_relu_quadratic(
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
            Xb = X_train[bidx]          # (B,d)
            yb = y_train[bidx]          # (B,)

            # forward
            H, A, f = forward(Xb, W, v) # H:(B,k), A:(B,k), f:(B,)

            # quadratic loss grad: g = dL/df
            B = Xb.shape[0]
            g = (2.0 / B) * (f - yb)    # (B,)

            # grad v
            grad_v = A.T @ g            # (k,)

            # backprop into H
            dA = g[:, None] * v[None, :]          # (B,k)
            dH = dA * (H > 0).astype(np.float32)  # (B,k)

            # grad W
            grad_W = dH.T @ Xb          # (k,d)

            # SGD update
            W -= lr * grad_W
            v -= lr * grad_v

            # log
            if (t % log_every) == 0:
                _, A_tr, f_tr = forward(X_train, W, v)
                _, A_te, f_te = forward(X_test,  W, v)
                tr_acc = acc_from_scores(f_tr, y_train)
                te_acc = acc_from_scores(f_te, y_test)
                iters.append(t)
                tr_accs.append(tr_acc)
                te_accs.append(te_acc)
                print(f"[k={k} iter {t:6d}] train_acc={tr_acc:.4f} test_acc={te_acc:.4f}")
            t += 1

    return W, v, np.array(iters), np.array(tr_accs), np.array(te_accs)

if __name__ == "__main__":
    X_train, y_train, X_test, y_test = load_mnist(data_dir="data", normalize=True)

    # for k in [5, 50, 200]:
    for k in [50, 200]:
        W, v, iters, tr_accs, te_accs = train_shallow_relu_quadratic(
            X_train, y_train, X_test, y_test,
            k=k, lr=1e-3, epochs=10, batch_size=10, log_every=200, seed=0
        )

        plot_multi_curves(
            curves=[(iters, tr_accs, "train"), (iters, te_accs, "test")],
            title=f"Shallow ReLU (Quadratic Loss) k={k}",
            xlabel="iteration",
            ylabel="accuracy",
            outpath=f"plot/shallow_relu_quadratic_k{k}.png",
        )

        print(f"[k={k}] Final test acc:", te_accs[-1])
