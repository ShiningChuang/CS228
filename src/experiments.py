import time
from dataclasses import dataclass
import numpy as np

from linear_classifier import loss_and_grad, sgd_step, sgd_minibatch, accuracy


@dataclass
class RunResult:
    iters: np.ndarray          # (T,)
    train_loss: np.ndarray     # (T,)
    test_acc: np.ndarray       # (T,)
    elapsed_sec: float
    W_final: np.ndarray


def run_experiment(
    X_train: np.ndarray,
    Y_train_oh: np.ndarray,
    y_test: np.ndarray,
    X_test: np.ndarray,
    *,
    B: int,
    ITR: int,
    lr: float,
    lam: float = 1e-4,
    seed: int = 0,
    eval_every: int = 50,
) -> RunResult:
    rng = np.random.default_rng(seed)
    W = np.zeros((10, 784), dtype=np.float32)

    iters = []
    losses = []
    accs = []

    t0 = time.time()
    for t in range(1, ITR + 1):
        idx = sgd_minibatch(X_train.shape[0], B, rng)
        Xb = X_train[idx]
        Yb = Y_train_oh[idx]

        loss, grad = loss_and_grad(W, Xb, Yb, lam=lam)
        W = sgd_step(W, grad, lr=lr)

        if (not np.isfinite(loss)) or (not np.isfinite(W).all()):
            raise RuntimeError(f"Diverged at iter={t}, loss={loss}")

        if t == 1 or t % eval_every == 0 or t == ITR:
            iters.append(t)
            losses.append(float(loss))
            accs.append(accuracy(W, X_test, y_test))

    elapsed = time.time() - t0
    return RunResult(
        iters=np.array(iters, dtype=np.int32),
        train_loss=np.array(losses, dtype=np.float32),
        test_acc=np.array(accs, dtype=np.float32),
        elapsed_sec=float(elapsed),
        W_final=W,
    )
