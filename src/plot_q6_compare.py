import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def main():
    hand = np.load("plots/q6_hand.npz")
    torch = np.load("plots/q6_torch.npz")

    Path("plots").mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 1, figsize=(7, 7), sharex=True)

    # ---- loss (top) ----
    axes[0].plot(hand["iters"], hand["train_loss"], label="Hand-coded")
    axes[0].plot(torch["iters"], torch["train_loss"], label="PyTorch", linestyle="--")
    axes[0].set_title("Q6 Comparison: Train loss & Test accuracy (B=100, same lr, W0=0)")
    axes[0].set_ylabel("train loss")
    axes[0].legend()

    # ---- acc (bottom) ----
    axes[1].plot(hand["iters"], hand["test_acc"], label="Hand-coded")
    axes[1].plot(torch["iters"], torch["test_acc"], label="PyTorch", linestyle="--")
    axes[1].set_xlabel("iteration")
    axes[1].set_ylabel("test accuracy")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("plots/q6_compare_hand_vs_torch.png", dpi=200)
    plt.close()

    print("Saved:", "plots/q6_compare_hand_vs_torch.png")

if __name__ == "__main__":
    main()
