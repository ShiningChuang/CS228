import torch
import torch.nn as nn
from torchvision.models import resnet18

device = "cuda" if torch.cuda.is_available() else "cpu"

# no use of pretrained weights
model = resnet18(weights=None)     

# CIFAR10 10 classes
model.fc = nn.Linear(model.fc.in_features, 10)  
model = model.to(device)

# training for 10 epochs with Adam optimizer and learning rate 0.001
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

criterion = nn.CrossEntropyLoss()
