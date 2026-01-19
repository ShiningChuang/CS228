import numpy as np
from data_mnist import load_mnist
from experiments import run_experiment
from plots_utils import plot_curve

def subset_data(X, Y_oh, Np, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.choice(X.shape[0], size=Np, replace=False)  # without replacement
    return X[idx], Y_oh[idx]

def main():
    X_train, y_train, Y_train_oh, X_test, y_test, Y_test_oh = load_mnist()

    B = 100
    lam = 1e-4

    lr = 0.01

    configs = [
        # (Nprime, ITR, eval_every)
        (100,   4000, 100),
        (500,   4000, 100),
        (1000,  4000, 100),
        (10000, 4000, 50),
    ]

    print("=== Q5: Dataset size study (B=100) ===")
    for (Nprime, ITR, eval_every) in configs:
        X_sub, Y_sub = subset_data(X_train, Y_train_oh, Nprime, seed=0)

        print(f"\n--- Running N'={Nprime}, B={B}, lr={lr}, ITR={ITR} ---")
        res = run_experiment(
            X_sub, Y_sub, y_test, X_test,
            B=B, ITR=ITR, lr=lr, lam=lam,
            eval_every=eval_every,
            seed=0,
        )
        print(f"N'={Nprime} elapsed_sec={res.elapsed_sec:.4f} final_test_acc={float(res.test_acc[-1]):.4f}")

        plot_curve(
            res.iters, res.train_loss,
            title=f"Train loss vs Iter (N'={Nprime}, B={B}, lr={lr})",
            xlabel="iteration",
            ylabel="train loss",
            outpath=f"plots/q5_N{Nprime}_loss.png",
        )
        plot_curve(
            res.iters, res.test_acc,
            title=f"Test acc vs Iter (N'={Nprime}, B={B}, lr={lr})",
            xlabel="iteration",
            ylabel="test accuracy",
            outpath=f"plots/q5_N{Nprime}_acc.png",
        )

if __name__ == "__main__":
    main()
