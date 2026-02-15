from torchvision import datasets, transforms
from torch.utils.data import Subset
import numpy as np
import torch

# normalize features (i.e. pixels) within each image (for each channel) to have zero mean and unit variance.
def per_image_standardize(x: torch.Tensor, eps: float = 1e-6):
    # for each image and for each channel
    mean = x.mean(dim=(1,2), keepdim=True)
    std  = x.std(dim=(1,2), keepdim=True)
    return (x - mean) / (std + eps)

"""
Forming your training data: CIFAR10 images are of size 32 × 32 and contains pictures corresponding to 10 classes (e.g. airplane, cat, dog, ...) 
and our goal is deducing which class the image corresponds to. The dataset has 50,000 training and 10,000 test examples. During this assignment, 
in order to simplify the computation, we will work with 10,000 training examples. You should obtain your training set by sampling 1,000 examples 
uniformly at random out of 5,000 for each class. Use the exact same dataset for each task of the assignment.
"""
def get_cifar10_subset(root="./data", n_per_class=1000, seed=66, train=True, transform=None):
    # transform = transforms.Compose([
    #     transforms.ToTensor(),
    # ])

    dataset = datasets.CIFAR10(root=root, train=train, download=True, transform=transform)
    targets = np.array(dataset.targets)
    # Fix the random seed, so the 10,000 images selected each time are exactly the same

    np.random.seed(seed)
    # Draw 1000 from each category
    selected_indices = []
    for cls in range(10):
        # Find all the image indices that belong to this category
        cls_indices = np.where(targets == cls)[0]

        chosen = np.random.choice(cls_indices, n_per_class, replace=False)
        selected_indices.extend(chosen.tolist())

    return Subset(dataset, selected_indices)