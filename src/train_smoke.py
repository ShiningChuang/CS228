import time
import numpy as np

from data_mnist import load_mnist
from linear_classifier import loss_and_grad, sgd_step, sgd_minibatch, accuracy

def main():
    X_train, y_train, Y_train_oh, X_test, y_test, Y_test_oh = load_mnist()

    rng = np.random.default_rng(0)
    W = np.zeros((10, 784), dtype=np.float32)

    B = 100
    ITR = 2000
    lr = 0.01
    lam = 1e-4

    t0 = time.time()
    for t in range(1, ITR + 1):
        idx = sgd_minibatch(X_train.shape[0], B, rng)
        Xb = X_train[idx]
        Yb = Y_train_oh[idx]

        loss, grad = loss_and_grad(W, Xb, Yb, lam=lam)
        W = sgd_step(W, grad, lr=lr)

        if t % 200 == 0:
            acc = accuracy(W, X_test, y_test)
            print(f"t={t:4d} loss={loss:.4f} test_acc={acc:.4f}")

    print("elapsed_sec:", time.time() - t0)

if __name__ == "__main__":
    main()
