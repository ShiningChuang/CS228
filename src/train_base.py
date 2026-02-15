import random
import numpy as np
import torch
from dataset import *
from ResNet import *
import matplotlib.pyplot as plt

def set_seed(seed=66):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(66)


train_subset = get_cifar10_subset(train=True, transform=base_transform)

# Use the entire test set for evaluation
test_set = datasets.CIFAR10(root="./data", train=False, download=True, transform=base_transform)

print("Train subset size:", len(train_subset))
print("Test set size:", len(test_set))

# verify the distribution of labels in the training subset
# from collections import Counter

# labels = [train_subset[i][1] for i in range(len(train_subset))]
# print("lagels:", labels)
# print(Counter(labels))

def accuracy_from_logits(logits, y):
    pred = logits.argmax(dim=1)
    return (pred == y).float().mean().item()

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total = 0

    for x, y in loader:
        # into GPU
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        bs = y.size(0)
        total_loss += loss.item() * bs
        total_correct += (logits.argmax(1) == y).sum().item()
        total += bs

    return total_loss / total, total_correct / total

# no need compute gradients and compute grapgh during evaluation
@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total = 0

    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)

        bs = y.size(0)
        total_loss += loss.item() * bs
        total_correct += (logits.argmax(1) == y).sum().item()
        total += bs

    return total_loss / total, total_correct / total


from torch.utils.data import DataLoader

train_loader = DataLoader(train_subset, batch_size=128, shuffle=True, num_workers=4, pin_memory=True)
test_loader  = DataLoader(test_set,  batch_size=256, shuffle=False, num_workers=4, pin_memory=True)

# 10 epochs as required
epochs = 10
history = {"train_loss": [], "train_acc": [], "test_acc": [], "test_loss": []}

for ep in range(1, epochs + 1):
    tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
    te_loss, te_acc = evaluate(model, test_loader, criterion, device)

    history["train_loss"].append(tr_loss)
    history["train_acc"].append(tr_acc)
    history["test_loss"].append(te_loss)
    history["test_acc"].append(te_acc)

    print(f"Epoch {ep:02d}/{epochs} | train loss {tr_loss:.4f} acc {tr_acc:.4f} | test acc {te_acc:.4f}")



# plotting test accuracy, training accuracy and training loss over epochs
xs = list(range(1, epochs + 1))

plt.figure()
plt.plot(xs, history["train_loss"])
plt.xlabel("Epoch"); plt.ylabel("Train Loss"); plt.title("Baseline: Train Loss")
plt.savefig("baseline_train_loss.png", dpi=150)

plt.figure()
plt.plot(xs, history["train_acc"])
plt.plot(xs, history["test_acc"])
plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.title("Baseline: Train/Test Accuracy")
plt.legend(["Train Acc", "Test Acc"])
plt.savefig("baseline_acc.png", dpi=150)
