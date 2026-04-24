import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from src.config import DEVICE, DEFAULT_BATCH_SIZE, DEFAULT_LEARNING_RATE
from src.models.network import SelfPruningNetwork
from src.training.loss import compute_sparsity_loss
from src.training.evaluate import evaluate
from src.data.loader import get_data_loaders


def train_model(
    target_lambda: float,
    num_epochs: int = 30,
    warmup_epochs: int = 5,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
) -> dict:

    print(f"\n{'='*70}")
    print(f"  Training with target lambda = {target_lambda}")
    print(f"  Warm-up: {warmup_epochs} epochs | Total: {num_epochs} epochs")
    print(f"{'='*70}")

    model = SelfPruningNetwork().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    criterion = nn.CrossEntropyLoss()

    train_loader, test_loader = get_data_loaders(batch_size)

    history = {
        "train_loss": [],
        "test_accuracy": [],
        "sparsity_1e2": [],
        "sparsity_1e3": [],
        "effective_lambda": [],
    }
    best_accuracy = 0.0
    best_model_state = None

    for epoch in range(1, num_epochs + 1):
        model.train()
        running_loss = 0.0
        running_cls_loss = 0.0
        running_sp_loss = 0.0
        num_batches = 0

        if epoch <= warmup_epochs:
            current_lambda = 0.0
        else:
            ramp_progress = (epoch - warmup_epochs) / (num_epochs - warmup_epochs)
            current_lambda = target_lambda * ramp_progress

        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)

            cls_loss = criterion(outputs, labels)
            sp_loss = compute_sparsity_loss(model)
            total_loss = cls_loss + current_lambda * sp_loss

            total_loss.backward()
            optimizer.step()

            running_loss += total_loss.item()
            running_cls_loss += cls_loss.item()
            running_sp_loss += sp_loss.item()
            num_batches += 1

        scheduler.step()

        avg_loss = running_loss / num_batches
        avg_cls = running_cls_loss / num_batches
        avg_sp = running_sp_loss / num_batches
        test_acc = evaluate(model, test_loader)
        sparsity_1e2 = model.compute_sparsity(threshold=1e-2)
        sparsity_1e3 = model.compute_sparsity(threshold=1e-3)

        history["train_loss"].append(avg_loss)
        history["test_accuracy"].append(test_acc)
        history["sparsity_1e2"].append(sparsity_1e2)
        history["sparsity_1e3"].append(sparsity_1e3)
        history["effective_lambda"].append(current_lambda)

        if test_acc > best_accuracy:
            best_accuracy = test_acc
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        phase = "WARMUP" if epoch <= warmup_epochs else "PRUNE "
        print(
            f"  [{phase}] Epoch {epoch:2d}/{num_epochs} | "
            f"Loss: {avg_loss:.4f} (cls={avg_cls:.4f}, sp={avg_sp:.4f}) | "
            f"lambda_eff: {current_lambda:.5f} | "
            f"Acc: {test_acc:.2f}% | "
            f"Sparsity: {sparsity_1e2:.1f}% (@1e-2) / {sparsity_1e3:.1f}% (@1e-3)"
        )

    model.load_state_dict(best_model_state)
    model = model.to(DEVICE)
    final_acc = evaluate(model, test_loader)
    final_sparsity_1e2 = model.compute_sparsity(threshold=1e-2)
    final_sparsity_1e3 = model.compute_sparsity(threshold=1e-3)
    param_summary = model.get_parameter_summary(threshold=1e-2)

    print(f"\n  >> Best Test Accuracy: {final_acc:.2f}%")
    print(f"  >> Final Sparsity (@1e-2): {final_sparsity_1e2:.1f}%")
    print(f"  >> Final Sparsity (@1e-3): {final_sparsity_1e3:.1f}%")
    print(f"  >> Total params: {param_summary['total_params']:,}")
    print(f"  >> Effective params: {param_summary['effective_params']:,}")
    print(f"  >> Parameter reduction: {param_summary['param_reduction_pct']:.1f}%")

    return {
        "model": model,
        "history": history,
        "best_accuracy": final_acc,
        "sparsity_1e2": final_sparsity_1e2,
        "sparsity_1e3": final_sparsity_1e3,
        "param_summary": param_summary,
        "target_lambda": target_lambda,
    }
