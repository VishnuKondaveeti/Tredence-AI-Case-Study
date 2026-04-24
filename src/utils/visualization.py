import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.models.prunable_linear import PrunableLinear
from src.models.network import SelfPruningNetwork


def plot_gate_distribution(model: SelfPruningNetwork, lambda_val: float, save_path: str):
    all_gates = []
    for module in model.modules():
        if isinstance(module, PrunableLinear):
            all_gates.append(module.get_gates().cpu().numpy().flatten())
    all_gates = np.concatenate(all_gates)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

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
