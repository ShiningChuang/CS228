import time
import numpy as np
import torch

from data_mnist import load_mnist
from plots_utils import plot_curve


def main():
    B = 100
    ITR = 6000
    lr = 0.01
    lam = 1e-4
    eval_every = 50
    seed = 0

    # --- data ---
    X_train, y_train, Y_train_oh, X_test, y_test, Y_test_oh = load_mnist()
    N = X_train.shape[0]

    # --- torch setup ---
    torch.manual_seed(seed)
    device = torch.device("cpu")

    Xtr = torch.from_numpy(X_train).to(device=device, dtype=torch.float32)      # (N,784)
    Ytr = torch.from_numpy(Y_train_oh).to(device=device, dtype=torch.float32)   # (N,10)
    Xte = torch.from_numpy(X_test).to(device=device, dtype=torch.float32)       # (10000,784)
    yte = torch.from_numpy(y_test).to(device=device, dtype=torch.long)          # (10000,)

    W = torch.zeros((10, 784), device=device, dtype=torch.float32, requires_grad=True)

    opt = torch.optim.SGD([W], lr=lr)

    iters, losses, accs = [], [], []

    t0 = time.time()
    for t in range(1, ITR + 1):
        idx = torch.randint(low=0, high=N, size=(B,), device=device)
        Xb = Xtr[idx]   # (B,784)
        Yb = Ytr[idx]   # (B,10)

        # forward: logits = Xb @ W.T
        logits = Xb @ W.t()      # (B,10)
        E = logits - Yb          # (B,10)

        # data_loss = 0.5 * mean(sum(E^2, axis=1))
        data_loss = 0.5 * torch.mean(torch.sum(E * E, dim=1))

        # reg_loss = 0.5 * lam * sum(W^2)
        reg_loss = 0.5 * lam * torch.sum(W * W)

        loss = data_loss + reg_loss

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        if t == 1 or t % eval_every == 0 or t == ITR:
            with torch.no_grad():
                # test accuracy
                logits_te = Xte @ W.t()
                y_hat = torch.argmax(logits_te, dim=1)
                acc = (y_hat == yte).float().mean().item()

            iters.append(t)
            losses.append(loss.item())
            accs.append(acc)

    elapsed = time.time() - t0
    print("torch elapsed_sec:", elapsed)
    print("torch final_test_acc:", accs[-1])

    # save plots
    plot_curve(iters, losses,
               title="Torch: Train loss vs Iter (B=100)",
               xlabel="iteration", ylabel="train loss",
               outpath="plots/q6_torch_loss.png")

    plot_curve(iters, accs,
               title="Torch: Test acc vs Iter (B=100)",
               xlabel="iteration", ylabel="test accuracy",
               outpath="plots/q6_torch_acc.png")
    np.savez(
    "plots/q6_torch.npz",
    iters=np.array(iters, dtype=np.int32),
    train_loss=np.array(losses, dtype=np.float32),
    test_acc=np.array(accs, dtype=np.float32),
)

if __name__ == "__main__":
    main()