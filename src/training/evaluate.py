import torch
from torch.utils.data import DataLoader

from src.config import DEVICE
from src.models.network import SelfPruningNetwork


def evaluate(model: SelfPruningNetwork, test_loader: DataLoader) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    return (correct / total) * 100.0
