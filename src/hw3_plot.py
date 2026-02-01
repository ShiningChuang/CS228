import json
from pathlib import Path

import numpy as np
from plots_utils import plot_multi_curves

def load_final_acc(tag: str, k: int, p: float):
    path = Path("results_hw3") / f"{tag}_k{k}_p{p}.json"
    with open(path, "r") as f:
        hist = json.load(f)
    return hist["train_acc"][-1], hist["test_acc"][-1]

def main():
    K = [1, 5, 15, 35]
    P = [0.1, 0.25, 0.5, 1.0]

    for tag in ["clean", "noisy"]:
        # 1) p=1.0: train/test acc vs k
        p = 1.0
        xs = K
        tr = []
        te = []
        for k in K:
            a_tr, a_te = load_final_acc(tag, k, p)
            tr.append(a_tr)
            te.append(a_te)

        plot_multi_curves(
            curves=[(xs, tr, "train"), (xs, te, "test")],
            title=f"{tag}: Accuracy vs k (p=1.0)",
            xlabel="k",
            ylabel="accuracy",
            outpath=f"plot/hw3_{tag}_acc_vs_k_p1.png",
        )

        # 2) train acc vs k for each p
        train_curves = []
        for p in P:
            ys = []
            for k in K:
                a_tr, _ = load_final_acc(tag, k, p)
                ys.append(a_tr)
            train_curves.append((xs, ys, f"p={p}"))
        plot_multi_curves(
            curves=train_curves,
            title=f"{tag}: Train accuracy vs k (vary p)",
            xlabel="k",
            ylabel="train accuracy",
            outpath=f"plot/hw3_{tag}_train_acc_vs_k_allp.png",
        )

        # 3) test acc vs k for each p
        test_curves = []
        for p in P:
            ys = []
            for k in K:
                _, a_te = load_final_acc(tag, k, p)
                ys.append(a_te)
            test_curves.append((xs, ys, f"p={p}"))
        plot_multi_curves(
            curves=test_curves,
            title=f"{tag}: Test accuracy vs k (vary p)",
            xlabel="k",
            ylabel="test accuracy",
            outpath=f"plot/hw3_{tag}_test_acc_vs_k_allp.png",
        )

    print("Plots saved in plot/")

if __name__ == "__main__":
    main()
