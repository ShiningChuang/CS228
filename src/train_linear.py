import numpy as np
import os

from data_mnist import load_mnist
from plots_utils import plot_multi_curves
from compute_utils import minibatch_indices, accuracy_from_scores, init_xavier_v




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
    # print(f"n: {n} d: {d}")

    # v = rng.normal(loc=0.0, scale=0.01, size=(d,)).astype(np.float32)
    v = init_xavier_v(d, rng)

    iters = []
    train_accs = []
    test_accs = []

    t = 0
    for ep in range(epochs):
        for bidx in minibatch_indices(n, batch_size, rng):
            # Xb size: (B, d)
            Xb = X_train[bidx]          
            # yb size: (B,)
            yb = y_train[bidx] 

            # forward: f = Xb @ v
            # v size: (d,)
            fb = Xb @ v  
            # (B,)               
            err = fb - yb               

            # loss = mean((fb - yb)^2)
            # d/dv: mean(err^2) = (2/B) * Xb^T @ err
            dv = (2.0 / Xb.shape[0]) * (Xb.T @ err)   # (d,)

            # update v
            v -= lr * dv.astype(np.float32)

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
    # print(os.path.dirname(os.path.abspath(__file__)))
    # print("Exists ../data ?", os.path.exists("./data"))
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
