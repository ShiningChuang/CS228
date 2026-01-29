import numpy as np

from data_mnist import load_mnist
from plots_utils import plot_multi_curves

def accuracy_from_scores(scores: np.ndarray, y: np.ndarray) -> float:
    # scores: (N,), y: (N,) in {0,1}
    pred = (scores > 0.5).astype(np.float32)
    return float((pred == y).mean())

def minibatch_indices(n: int, batch_size: int, rng: np.random.Generator):
    idx = np.arange(n)
    rng.shuffle(idx)
    for start in range(0, n, batch_size):
        yield idx[start:start + batch_size]

def train_linear_sgd(
    X_train, y_train, X_test, y_test,
    lr=1e-2,
    epochs=10,
    batch_size=10,
    log_every=200,
    seed=0,
):
    rng = np.random.default_rng(seed)
    n, d = X_train.shape

    # v initialization (simple, small random)
    v = rng.normal(loc=0.0, scale=0.01, size=(d,)).astype(np.float32)

    iters = []
    train_accs = []
    test_accs = []

    t = 0
    for ep in range(epochs):
        for bidx in minibatch_indices(n, batch_size, rng):
            Xb = X_train[bidx]          # (B, d)
            yb = y_train[bidx]          # (B,)

            # forward: f = Xb @ v
            fb = Xb @ v                 # (B,)
            err = fb - yb               # (B,)

            # loss = mean((fb - yb)^2)
            # grad w.r.t v: d/dv mean(err^2) = (2/B) * Xb^T @ err
            grad_v = (2.0 / Xb.shape[0]) * (Xb.T @ err)   # (d,)

            # SGD update
            v -= lr * grad_v.astype(np.float32)

            # logging
            if (t % log_every) == 0:
                train_scores = X_train @ v
                test_scores = X_test @ v
                tr_acc = accuracy_from_scores(train_scores, y_train)
                te_acc = accuracy_from_scores(test_scores, y_test)

                iters.append(t)
                train_accs.append(tr_acc)
                test_accs.append(te_acc)

                print(f"[iter {t:6d}] train_acc={tr_acc:.4f} test_acc={te_acc:.4f}")
            t += 1

    return v, np.array(iters), np.array(train_accs), np.array(test_accs)

if __name__ == "__main__":
    X_train, y_train, X_test, y_test = load_mnist(data_dir="data", normalize=True)

    v, iters, tr_accs, te_accs = train_linear_sgd(
        X_train, y_train, X_test, y_test,
        lr=1e-4,
        epochs=10,
        batch_size=10,
        log_every=200,
        seed=0,
    )

    plot_multi_curves(
        curves=[(iters, tr_accs, "train"), (iters, te_accs, "test")],
        title="Linear (Squared Loss) Accuracy vs Iteration",
        xlabel="iteration",
        ylabel="accuracy",
        outpath="plot/linear_squared_acc.png",
    )

    print("Final test acc:", te_accs[-1])
