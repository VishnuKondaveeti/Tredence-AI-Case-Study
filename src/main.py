import os
import json
import time
import torch

from src.config import DEVICE, OUTPUT_DIR, DEFAULT_LAMBDA_VALUES, DEFAULT_NUM_EPOCHS, DEFAULT_WARMUP_EPOCHS
from src.training.trainer import train_model
from src.utils.visualization import plot_gate_distribution, plot_training_curves


def main():
    print(f"[INFO] Using device: {DEVICE}")
    if DEVICE.type == "cuda":
        print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")
    print(f"[INFO] Outputs will be saved to: {OUTPUT_DIR}")

    start_time = time.time()

    LAMBDA_VALUES = DEFAULT_LAMBDA_VALUES
    NUM_EPOCHS = DEFAULT_NUM_EPOCHS
    WARMUP_EPOCHS = DEFAULT_WARMUP_EPOCHS

    all_results = []

    for lam in LAMBDA_VALUES:
        result = train_model(
            target_lambda=lam,
            num_epochs=NUM_EPOCHS,
            warmup_epochs=WARMUP_EPOCHS,
        )
        all_results.append(result)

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

    results_path = os.path.join(OUTPUT_DIR, "results.json")
    with open(results_path, "w") as f:
        json.dump(results_for_report, f, indent=2)

    pruned_results = [r for r in all_results if r["target_lambda"] > 0]
    best_pruned = max(pruned_results, key=lambda r: r["sparsity_1e2"])
    plot_gate_distribution(
        best_pruned["model"],
        best_pruned["target_lambda"],
        os.path.join(OUTPUT_DIR, "gate_distribution.png"),
    )

    plot_training_curves(all_results, os.path.join(OUTPUT_DIR, "training_curves.png"))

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
