import random
import numpy as np
import torch
from dataset import *
from ResNet import *
import matplotlib.pyplot as plt
import torch.nn.functional as F


alpha = 0.4
cutout_enabled = True
standard = True

class RandomHFlip:
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, x: torch.Tensor):
        if random.random() > self.p or not standard:
            return x
        # here is width dimension, flip the image horizontally
        return torch.flip(x, dims=[2])  

class RandomShift:
    def __init__(self, k=4, pad_mode="constant"):
        self.k = k
        self.pad_mode = pad_mode

    def __call__(self, x: torch.Tensor):
        if not standard:
            return x
        C, H, W = x.shape
        k = self.k

        dy = random.randint(-k, k)
        dx = random.randint(-k, k)

        # pad zero by k on all sides, then crop 32*32 at shifted location
        x_pad = F.pad(x, (k, k, k, k), mode="constant", value=0.0)

        # crop start is from (k, k). apply shift by adding dx or dy
        y1 = k + dy
        x1 = k + dx
        y2 = y1 + H
        x2 = x1 + W

        return x_pad[:, y1:y2, x1:x2]


# used for transforms.Compose()
class Cutout:
    def __init__(self, k=16, p=0.5):
        self.k = k
        self.p = p

    def __call__(self, x: torch.Tensor):
        if not cutout_enabled or random.random() > self.p:
            return x

        C, H, W = x.shape
        half = self.k // 2

        # random pixel which serves as the center of your cutout mask
        cy = random.randint(0, H - 1)
        cx = random.randint(0, W - 1)

        # cut area
        y1 = max(0, cy - half)
        y2 = min(H, cy + half)
        x1 = max(0, cx - half)
        x2 = min(W, cx + half)

        # cutout the square region centered at (cx, cy)
        x[:, y1:y2, x1:x2] = 0.0
        return x


def mixup_batch(x, y, alpha: float):
    # disable mixup if alpha <= 0
    if alpha <= 0:
        return x, y, y, 1.0

    # lambda ~ beta(alpha, alpha)
    lam = torch.distributions.Beta(alpha, alpha).sample().item()

    batch_size = x.size(0)

    # find the matching index for mixup, e.g. if batch size is 4, index could be [2, 0, 3, 1]
    index = torch.randperm(batch_size, device=x.device)

    # mixup the input images and labels according to the formula in the question description
    mixed_x = lam * x + (1 - lam) * x[index]

    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

# loss for mixup
def mixup_criterion(criterion, logits, y_a, y_b, lam: float):
    return lam * criterion(logits, y_a) + (1 - lam) * criterion(logits, y_b)


def set_seed(seed=66):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(66)

train_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Lambda(per_image_standardize),
        Cutout(k=16, p=0.5),
        RandomHFlip(p=0.5),
        RandomShift(k=4),
    ])

test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Lambda(per_image_standardize)
    ])

train_subset = get_cifar10_subset(train=True, transform=train_transform)

# Use the entire test set for evaluation
test_set = datasets.CIFAR10(root="./data", train=False, download=True, transform=test_transform)

print("Train subset size:", len(train_subset))
print("Test set size:", len(test_set))
print("alpha:", alpha)
print("cutout enabled:", cutout_enabled)
print("standard augmentation enabled:", standard)

# verify the distribution of labels in the training subset
# from collections import Counter

# labels = [train_subset[i][1] for i in range(len(train_subset))]
# print("lagels:", labels)
# print(Counter(labels))

def accuracy_from_logits(logits, y):
    pred = logits.argmax(dim=1)
    return (pred == y).float().mean().item()

def train_one_epoch(model, loader, optimizer, criterion, device, alpha: float = 0.0):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total = 0

    for x, y in loader:
        # into GPU
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        # logits = model(x)
        # loss = criterion(logits, y)

        # Mixup for training
        x, y_a, y_b, lam = mixup_batch(x, y, alpha=alpha)
        logits = model(x)
        loss = mixup_criterion(criterion, logits, y_a, y_b, lam)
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
    tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, criterion, device, alpha)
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
plt.xlabel("Epoch"); plt.ylabel("Train Loss"); plt.title(f"All Augmentations: Train Loss")
plt.savefig(f"./plot/all_train_loss.png", dpi=150)

plt.figure()
plt.plot(xs, history["train_acc"])
plt.plot(xs, history["test_acc"])
plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.title(f"All Augmentations: Train/Test Accuracy")
plt.legend(["Train Acc", "Test Acc"])
plt.savefig(f"./plot/all_acc.png", dpi=150)