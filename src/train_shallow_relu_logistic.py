import numpy as np
from data_mnist import load_mnist
from plots_utils import plot_multi_curves

from compute_utils import init_xavier_w_v, sigmoid, accuracy_from_scores, minibatch_indices, forward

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
    W, v = init_xavier_w_v(k, d, rng)

    iters, tr_accs, te_accs = [], [], []
    t = 0
    for ep in range(epochs):
        for bidx in minibatch_indices(n, batch_size, rng):
            Xb = X_train[bidx]
            yb = y_train[bidx]

            # forward
            # notice that f is logit
            H, A, f = forward(Xb, W, v)      

            # logistic loss grad on logits: df = (sigmoid(f) - y)/B
            B = Xb.shape[0]
            p = sigmoid(f)
            df = (p - yb) / B   # (B,)

            # backprop into v
            dv = A.T @ df   # (k,)

            # backprop into W
            dA = df[:, None] * v[None, :]   # (B,k)
            dH = dA * (H > 0).astype(np.float32)    # (B,k)
            dW = dH.T @ Xb  # (k,d)

            # update
            W -= lr * dW
            v -= lr * dv

            # log
            if (t % log_every) == 0:
                _, _, f_tr = forward(X_train, W, v)
                _, _, f_te = forward(X_test,  W, v)
                # notice add simoid
                tr_acc = accuracy_from_scores(sigmoid(f_tr), y_train)
                te_acc = accuracy_from_scores(sigmoid(f_te), y_test)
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
