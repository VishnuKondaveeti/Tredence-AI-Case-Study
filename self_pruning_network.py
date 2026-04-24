"""
Self-Pruning Neural Network for CIFAR-10
=========================================
Tredence Analytics - AI Engineering Intern Case Study

This script implements a neural network that learns to prune itself during training.
Each weight is associated with a learnable "gate" parameter. Through L1 regularization
on the sigmoid-activated gates, the network drives unnecessary connections to zero,
producing a sparse and efficient model.

Contents:
    Part 1 - PrunableLinear: Custom gated linear layer
    Part 2 - SelfPruningNetwork: CNN + PrunableLinear architecture
    Part 3 - Data loading (CIFAR-10)
    Part 4 - Sparsity loss and evaluation
    Part 5 - Training loop with lambda warm-up
    Part 6 - Visualization (gate distribution + training curves)
    Part 7 - Main execution (multi-lambda comparison)
"""

import os
import json
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms


# ========================== CONFIGURATION ==========================

# Reproducibility - fixed seeds ensure identical results across runs
SEED = 42
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
np.random.seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# Automatically use GPU if available, otherwise fall back to CPU
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# All generated outputs (plots, model, results) go here
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# CIFAR-10 normalization statistics (precomputed per-channel mean/std)
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


# ========================== PART 1: PRUNABLE LINEAR LAYER ==========================

class PrunableLinear(nn.Module):
    """
    Custom linear layer with learnable gate parameters for dynamic weight pruning.

    For each weight w_ij, there is a corresponding gate_score s_ij.
    Forward pass:
        1. gates = sigmoid(gate_scores)        -> values in [0, 1]
        2. pruned_weights = weight * gates      -> element-wise gating
        3. output = input @ pruned_weights.T + bias

    Gradient Flow:
        - sigmoid is smooth and differentiable everywhere (no hard thresholds)
        - No .detach() is used anywhere - full gradient flow is maintained
        - Both weight and gate_scores are nn.Parameter, updated by the optimizer
        - Chain rule: loss -> output -> pruned_weights -> (weight, gates) -> gate_scores
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Standard weight and bias (same as nn.Linear)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features))

        # Gate scores - same shape as weight, also optimized by the optimizer.
        # Initialized to +2.0 so sigmoid(2.0) ~ 0.88 -> all gates start "open"
        self.gate_scores = nn.Parameter(torch.empty(out_features, in_features))

        self._initialize_parameters()

    def _initialize_parameters(self):
        # Kaiming init for weights (standard for ReLU networks)
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))
        fan_in = self.in_features
        bound = 1 / np.sqrt(fan_in)
        nn.init.uniform_(self.bias, -bound, bound)
        # Gates start open - sparsity loss will push unimportant ones to zero
        nn.init.constant_(self.gate_scores, 2.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # No .detach() here - gradients flow through both weight and gate_scores
        gates = torch.sigmoid(self.gate_scores)
        pruned_weights = self.weight * gates   # gate near 0 = weight is pruned
        return F.linear(x, pruned_weights, self.bias)

    def get_gates(self) -> torch.Tensor:
        """Return gate values detached from compute graph (for analysis only)."""
        return torch.sigmoid(self.gate_scores).detach()

    def get_num_active_params(self, threshold: float = 1e-2) -> tuple:
        """Count how many weights have gate values above the pruning threshold."""
        gates = torch.sigmoid(self.gate_scores).detach()
        total = gates.numel()
        active = (gates >= threshold).sum().item()
        return active, total

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, gated=True"


# ========================== PART 2: NETWORK ARCHITECTURE ==========================

class SelfPruningNetwork(nn.Module):
    """
    CNN + PrunableLinear hybrid for CIFAR-10 classification.

    - Conv layers: standard feature extraction (not pruned, already efficient)
    - PrunableLinear layers: classifier head where pruning has the most impact
      (these hold ~2.2M of the ~5M total parameters)
    """

    def __init__(self):
        super().__init__()

        # Convolutional feature extractor (standard, not pruned)
        self.features = nn.Sequential(
            # Block 1: 3 -> 64 channels, 32x32 -> 16x16
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.1),

            # Block 2: 64 -> 128 channels, 16x16 -> 8x8
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.2),

            # Block 3: 128 -> 256 channels, 8x8 -> 4x4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.3),
        )

        # Prunable classifier head - this is where pruning happens
        self.classifier = nn.Sequential(
            PrunableLinear(256 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            PrunableLinear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            PrunableLinear(256, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.view(x.size(0), -1)    # Flatten: (B, 256, 4, 4) -> (B, 4096)
        x = self.classifier(x)
        return x

    def get_all_gates(self) -> torch.Tensor:
        """Collect all gate values across PrunableLinear layers (IN compute graph)."""
        all_gates = []
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                # No detach - must stay in compute graph for backprop
                gates = torch.sigmoid(module.gate_scores)
                all_gates.append(gates.view(-1))
        return torch.cat(all_gates)

    def compute_sparsity(self, threshold: float = 1e-2) -> float:
        """Percentage of weights whose gate value is below the threshold."""
        all_gates = []
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                all_gates.append(module.get_gates().view(-1))
        all_gates = torch.cat(all_gates)
        pruned = (all_gates < threshold).sum().item()
        total = all_gates.numel()
        return (pruned / total) * 100.0

    def get_parameter_summary(self, threshold: float = 1e-2) -> dict:
        """Compare total vs effective parameters to estimate memory reduction."""
        total_prunable = 0
        active_prunable = 0
        total_conv = 0

        for module in self.modules():
            if isinstance(module, PrunableLinear):
                active, total = module.get_num_active_params(threshold)
                total_prunable += total
                active_prunable += active
            elif isinstance(module, (nn.Conv2d, nn.BatchNorm2d)):
                for param in module.parameters():
                    total_conv += param.numel()

        total_all = sum(p.numel() for p in self.parameters())
        pruned_away = total_prunable - active_prunable
        effective = total_all - pruned_away

        return {
            "total_params": total_all,
            "total_prunable_weights": total_prunable,
            "active_prunable_weights": active_prunable,
            "pruned_weights": pruned_away,
            "effective_params": effective,
            "conv_params": total_conv,
            "param_reduction_pct": (pruned_away / total_all) * 100.0 if total_all > 0 else 0,
        }


# ========================== PART 3: DATA LOADING ==========================

def get_data_loaders(batch_size: int = 128) -> tuple:
    """Load CIFAR-10 with augmentation (train) and normalization only (test)."""
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

    train_dataset = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=train_transform
    )
    test_dataset = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=test_transform
    )

    # On Windows CPU, num_workers>0 causes spawn import errors; pin_memory needs CUDA
    use_cuda = DEVICE.type == "cuda"
    num_workers = 2 if use_cuda else 0
    pin_memory = use_cuda

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory
    )

    return train_loader, test_loader


# ========================== PART 4: LOSS AND EVALUATION ==========================

def compute_sparsity_loss(model: SelfPruningNetwork) -> torch.Tensor:
    """
    L1 regularization on gate values to encourage sparsity.

    Since gates = sigmoid(gate_scores) are always positive,
    L1 norm simplifies to: mean(all_gates).

    L1 gradient is constant (not proportional to value like L2),
    so it pushes even small gate values all the way to zero.
    """
    all_gates = model.get_all_gates()  # Stays in compute graph for backprop
    return all_gates.mean()


def evaluate(model: SelfPruningNetwork, test_loader: DataLoader) -> float:
    """Calculate test accuracy (%)."""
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


# ========================== PART 5: TRAINING LOOP ==========================

def train_model(
    target_lambda: float,
    num_epochs: int = 30,
    warmup_epochs: int = 5,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
) -> dict:
    """
    Train a SelfPruningNetwork with the given target lambda.

    Lambda Warm-Up Strategy (prevents model collapse at high lambda):
        - Epochs 1 to warmup_epochs: lambda=0, pure classification training
        - Epochs warmup_epochs to num_epochs: lambda linearly ramps to target
    """
    print(f"\n{'='*70}")
    print(f"  Training with target lambda = {target_lambda}")
    print(f"  Warm-up: {warmup_epochs} epochs | Total: {num_epochs} epochs")
    print(f"{'='*70}")

    model = SelfPruningNetwork().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    criterion = nn.CrossEntropyLoss()

    train_loader, test_loader = get_data_loaders(batch_size)

    # Track metrics per epoch for plotting
    history = {
        "train_loss": [],
        "test_accuracy": [],
        "sparsity_1e2": [],        # sparsity at threshold 1e-2
        "sparsity_1e3": [],        # sparsity at threshold 1e-3 (stricter)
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

        # Lambda warm-up: no sparsity pressure during warm-up, then linear ramp
        if epoch <= warmup_epochs:
            current_lambda = 0.0
        else:
            ramp_progress = (epoch - warmup_epochs) / (num_epochs - warmup_epochs)
            current_lambda = target_lambda * ramp_progress

        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)

            # Total Loss = CrossEntropy + lambda * L1(gates)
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

        # Epoch metrics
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

        # Save best model checkpoint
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

    # Restore best model for final evaluation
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


# ========================== PART 6: VISUALIZATION ==========================

def plot_gate_distribution(model: SelfPruningNetwork, lambda_val: float, save_path: str):
    """
    Plot gate value histogram. A successful model shows bimodal distribution:
    large spike at 0 (pruned) + cluster away from 0 (retained).
    """
    all_gates = []
    for module in model.modules():
        if isinstance(module, PrunableLinear):
            all_gates.append(module.get_gates().cpu().numpy().flatten())
    all_gates = np.concatenate(all_gates)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Linear scale
    axes[0].hist(all_gates, bins=100, color="#4F46E5", edgecolor="white",
                 linewidth=0.5, alpha=0.85)
    axes[0].set_xlabel("Gate Value", fontsize=12)
    axes[0].set_ylabel("Count", fontsize=12)
    axes[0].set_title(f"Gate Value Distribution (lambda = {lambda_val})",
                      fontsize=13, fontweight="bold")
    axes[0].axvline(x=0.01, color="#EF4444", linestyle="--", linewidth=1.5,
                    label="Threshold = 0.01")
    axes[0].legend(fontsize=10)
    axes[0].grid(axis="y", alpha=0.3)

    # Log scale (shows tail detail better)
    axes[1].hist(all_gates, bins=100, color="#10B981", edgecolor="white",
                 linewidth=0.5, alpha=0.85, log=True)
    axes[1].set_xlabel("Gate Value", fontsize=12)
    axes[1].set_ylabel("Count (log scale)", fontsize=12)
    axes[1].set_title(f"Gate Value Distribution - Log Scale (lambda = {lambda_val})",
                      fontsize=13, fontweight="bold")
    axes[1].axvline(x=0.01, color="#EF4444", linestyle="--", linewidth=1.5,
                    label="Threshold = 0.01")
    axes[1].legend(fontsize=10)
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [PLOT] Gate distribution saved to: {save_path}")


def plot_training_curves(all_results: list, save_path: str):
    """Plot accuracy, sparsity, and loss curves across epochs for all lambda values."""
    fig, axes = plt.subplots(1, 3, figsize=(20, 5))
    colors = ["#6366F1", "#F59E0B", "#EF4444", "#10B981", "#8B5CF6"]

    for i, result in enumerate(all_results):
        lam = result["target_lambda"]
        hist = result["history"]
        epochs = range(1, len(hist["test_accuracy"]) + 1)
        color = colors[i % len(colors)]
        label = f"lambda = {lam}"

        axes[0].plot(epochs, hist["test_accuracy"], color=color, linewidth=2,
                     label=label, marker="o", markersize=3)
        axes[1].plot(epochs, hist["sparsity_1e2"], color=color, linewidth=2,
                     label=label, marker="s", markersize=3)
        axes[2].plot(epochs, hist["train_loss"], color=color, linewidth=2,
                     label=label, marker="^", markersize=3)

    axes[0].set_xlabel("Epoch", fontsize=12)
    axes[0].set_ylabel("Test Accuracy (%)", fontsize=12)
    axes[0].set_title("Test Accuracy Over Training", fontsize=13, fontweight="bold")
    axes[0].legend(fontsize=10)
    axes[0].grid(alpha=0.3)

    axes[1].set_xlabel("Epoch", fontsize=12)
    axes[1].set_ylabel("Sparsity (%) @ threshold=1e-2", fontsize=12)
    axes[1].set_title("Sparsity Level Over Training", fontsize=13, fontweight="bold")
    axes[1].legend(fontsize=10)
    axes[1].grid(alpha=0.3)

    axes[2].set_xlabel("Epoch", fontsize=12)
    axes[2].set_ylabel("Training Loss", fontsize=12)
    axes[2].set_title("Training Loss Over Training", fontsize=13, fontweight="bold")
    axes[2].legend(fontsize=10)
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [PLOT] Training curves saved to: {save_path}")


# ========================== PART 7: MAIN EXECUTION ==========================

def main():
    """Train models across multiple lambda values and generate all outputs."""
    print(f"[INFO] Using device: {DEVICE}")
    if DEVICE.type == "cuda":
        print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")
    print(f"[INFO] Outputs will be saved to: {OUTPUT_DIR}")

    start_time = time.time()

    # Lambda values: baseline (0) + three pruning levels
    LAMBDA_VALUES = [0, 1e-4, 1e-3, 5e-3]
    NUM_EPOCHS = 30
    WARMUP_EPOCHS = 5

    all_results = []

    for lam in LAMBDA_VALUES:
        result = train_model(
            target_lambda=lam,
            num_epochs=NUM_EPOCHS,
            warmup_epochs=WARMUP_EPOCHS,
        )
        all_results.append(result)

    # ---- Print results table ----
    print(f"\n{'='*70}")
    print("  FINAL RESULTS SUMMARY")
    print(f"{'='*70}")
    print(f"{'Lambda':<12} {'Accuracy':<12} {'Sparsity@1e-2':<16} {'Sparsity@1e-3':<16} "
          f"{'Total Params':<15} {'Effective':<15} {'Reduction':<12}")
    print("-" * 98)

    results_for_report = []
    for r in all_results:
        ps = r["param_summary"]
        print(
            f"{r['target_lambda']:<12.5f} "
            f"{r['best_accuracy']:<12.2f} "
            f"{r['sparsity_1e2']:<16.1f} "
            f"{r['sparsity_1e3']:<16.1f} "
            f"{ps['total_params']:<15,} "
            f"{ps['effective_params']:<15,} "
            f"{ps['param_reduction_pct']:<12.1f}"
        )
        results_for_report.append({
            "lambda": r["target_lambda"],
            "accuracy": r["best_accuracy"],
            "sparsity_1e2": r["sparsity_1e2"],
            "sparsity_1e3": r["sparsity_1e3"],
            "total_params": ps["total_params"],
            "effective_params": ps["effective_params"],
            "reduction_pct": ps["param_reduction_pct"],
        })

    # ---- Save results JSON ----
    results_path = os.path.join(OUTPUT_DIR, "results.json")
    with open(results_path, "w") as f:
        json.dump(results_for_report, f, indent=2)

    # ---- Generate gate distribution plot for most pruned model ----
    pruned_results = [r for r in all_results if r["target_lambda"] > 0]
    best_pruned = max(pruned_results, key=lambda r: r["sparsity_1e2"])
    plot_gate_distribution(
        best_pruned["model"],
        best_pruned["target_lambda"],
        os.path.join(OUTPUT_DIR, "gate_distribution.png"),
    )

    # ---- Generate training curves plot ----
    plot_training_curves(all_results, os.path.join(OUTPUT_DIR, "training_curves.png"))

    # ---- Save best model ----
    best_overall = max(all_results, key=lambda r: r["best_accuracy"])
    model_path = os.path.join(OUTPUT_DIR, "best_model.pth")
    torch.save(best_overall["model"].state_dict(), model_path)
    print(f"\n  [SAVE] Best model saved to: {model_path}")

    elapsed = time.time() - start_time
    print(f"\n  Total training time: {elapsed/60:.1f} minutes")
    print(f"  Results saved to: {results_path}")
    print(f"  Done!")


if __name__ == "__main__":
    main()
