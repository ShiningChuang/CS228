from pathlib import Path
import matplotlib.pyplot as plt

def plot_curve(xs, ys, title, xlabel, ylabel, outpath: str):
    Path(outpath).parent.mkdir(parents=True, exist_ok=True)
    plt.figure()
    plt.plot(xs, ys)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def plot_multi_curves(curves, title, xlabel, ylabel, outpath):
    """
    curves: list of (xs, ys, label)
    """
    Path(outpath).parent.mkdir(parents=True, exist_ok=True)
    plt.figure()
    for xs, ys, label in curves:
        plt.plot(xs, ys, label=label)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()