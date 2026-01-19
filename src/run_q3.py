from data_mnist import load_mnist
from experiments import run_experiment
from plots_utils import plot_curve
from plots_utils import plot_multi_curves

def main():
    X_train, y_train, Y_train_oh, X_test, y_test, Y_test_oh = load_mnist()

    loss_curves = []
    acc_curves = []
    configs = [
        # (B, lr, ITR, eval_every)
        (1,    0.0005, 12000, 200),
        (10,   0.0015,  8000, 200),
        (100,  0.01,   6000, 50),
        (1000, 0.05,   1000, 20),
    ]

    lam = 1e-4

    print("=== Q3: Batch size study ===")
    for (B, lr, ITR, eval_every) in configs:
        print(f"\n--- Running B={B}, lr={lr}, ITR={ITR} ---")
        res = run_experiment(
            X_train, Y_train_oh, y_test, X_test,
            B=B, ITR=ITR, lr=lr, lam=lam,
            eval_every=eval_every,
            seed=0,
        )
        print(f"B={B} elapsed_sec={res.elapsed_sec:.4f} final_test_acc={float(res.test_acc[-1]):.4f}")

        loss_curves.append(
            (res.iters, res.train_loss, f"B={B}")
        )
        acc_curves.append(
            (res.iters, res.test_acc, f"B={B}")
        )

        # plot_curve(
        #     res.iters, res.train_loss,
        #     title=f"Train loss vs Iter (B={B}, lr={lr})",
        #     xlabel="iteration",
        #     ylabel="train loss",
        #     outpath=f"plots/q3_B{B}_loss.png",
        # )
        # plot_curve(
        #     res.iters, res.test_acc,
        #     title=f"Test acc vs Iter (B={B}, lr={lr})",
        #     xlabel="iteration",
        #     ylabel="test accuracy",
        #     outpath=f"plots/q3_B{B}_acc.png",
        # )
    plot_multi_curves(
        loss_curves,
        title="Train loss vs Iter (different batch sizes)",
        xlabel="iteration",
        ylabel="train loss",
        outpath="plots/q3_all_loss.png",
    )

    plot_multi_curves(
        acc_curves,
        title="Test accuracy vs Iter (different batch sizes)",
        xlabel="iteration",
        ylabel="test accuracy",
        outpath="plots/q3_all_acc.png",
    )

if __name__ == "__main__":
    main()
