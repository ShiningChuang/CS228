from data_mnist import load_mnist
from experiments import run_experiment
from plots_utils import plot_curve
import numpy as np

def main():
    X_train, y_train, Y_train_oh, X_test, y_test, Y_test_oh = load_mnist()

    res = run_experiment(
        X_train, Y_train_oh, y_test, X_test,
        B=100, ITR=6000, lr=0.01, lam=1e-4,
        eval_every=50,
    )

    print("elapsed_sec:", res.elapsed_sec)
    print("final_test_acc:", float(res.test_acc[-1]))

    plot_curve(res.iters, res.train_loss,
               title="Train loss vs Iter (B=100)",
               xlabel="iteration",
               ylabel="train loss",
               outpath="plots/smoke_loss.png")

    plot_curve(res.iters, res.test_acc,
               title="Test acc vs Iter (B=100)",
               xlabel="iteration",
               ylabel="test accuracy",
               outpath="plots/smoke_acc.png")

    
    np.savez(
        "plots/q6_hand.npz",
        iters=res.iters,
        train_loss=res.train_loss,
        test_acc=res.test_acc,
    )


if __name__ == "__main__":
    main()
