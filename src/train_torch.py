import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from data_mnist import load_mnist


class NumpyMNIST(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X).float()        
        self.y = torch.from_numpy(y).long()
    def __len__(self):
        return self.X.shape[0]
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class ShallowNet(nn.Module):
    def __init__(self, k: int, p_keep: float):
        super().__init__()
        self.fc1 = nn.Linear(784, k, bias=True)
        # ReLU activation
        self.relu = nn.ReLU()
        self.drop = nn.Dropout(p=1.0 - p_keep)
        self.fc2 = nn.Linear(k, 10, bias=True)
        self._init_he()

    # He initialization
    def _init_he(self):
        nn.init.kaiming_normal_(self.fc1.weight, nonlinearity="relu")
        nn.init.zeros_(self.fc1.bias)
        nn.init.kaiming_normal_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        logits = self.fc2(self.drop(self.relu(self.fc1(x))))
        # print("logits: ", logits)
        return logits


@torch.no_grad()
def eval_loop(model, loader, device):
    model.eval()
    ce_sum = 0.0
    correct = 0
    total = 0
    ce = nn.CrossEntropyLoss(reduction="sum")
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = ce(logits, y)
        ce_sum += float(loss.item())
        pred = logits.argmax(dim=1)
        correct += int((pred == y).sum().item())
        total += y.size(0)
    return ce_sum / total, correct / total


def train_one(k, p_keep, noisy, seed=0, epochs=80, batch_size=128, lr=1e-3):
    X_train, y_train, X_test, y_test = load_mnist(
        data_dir="data",
        normalize=True,
        use_10k=True,
        per_class=1000,
        noisy=noisy,
        noise_frac=0.45,
        seed=seed,
    )
    train_ds = NumpyMNIST(X_train, y_train)
    test_ds = NumpyMNIST(X_test, y_test)

    # build data loader
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = ShallowNet(k=k, p_keep=p_keep).to(device)

    # use Adam optimizer
    opt = optim.Adam(model.parameters(), lr=lr)
    
    # use cross-entropy loss
    ce = nn.CrossEntropyLoss()

    hist = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}

    # epochs = 80
    for ep in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        correct = 0
        total = 0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            opt.zero_grad()

            # forward
            logits = model(x)
            
            # compute loss
            loss = ce(logits, y)

            # backward
            loss.backward()

            # update
            opt.step()

            loss_sum += float(loss.item()) * y.size(0)
            pred = logits.argmax(dim=1)
            correct += int((pred == y).sum().item())
            total += y.size(0)

        train_loss = loss_sum / total
        train_acc = correct / total
        test_loss, test_acc = eval_loop(model, test_loader, device)

        hist["train_loss"].append(train_loss)
        hist["train_acc"].append(train_acc)
        hist["test_loss"].append(test_loss)
        hist["test_acc"].append(test_acc)

        if ep == 1 or ep % 10 == 0:
            print(f"[noisy={noisy} k={k} p={p_keep} ep={ep:3d}] "
                  f"train_acc={train_acc:.4f} test_acc={test_acc:.4f}")

    return hist


def main():
    K = [1, 5, 15, 35]
    P = [0.1, 0.25, 0.5, 1.0]

    out_dir = Path("results_hw3")
    out_dir.mkdir(parents=True, exist_ok=True)

    for noisy in [False, True]:
        tag = "noisy" if noisy else "clean"
        for k in K:
            for p in P:
                print(f"\n=== RUN {tag}: k={k}, p_keep={p} ===")
                hist = train_one(k=k, p_keep=p, noisy=noisy, seed=0)
                with open(out_dir / f"{tag}_k{k}_p{p}.json", "w") as f:
                    json.dump(hist, f)

    print("Done. Results saved")

if __name__ == "__main__":
    main()
