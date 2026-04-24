# Self-Pruning Neural Network

**Tredence Analytics - AI Engineering Intern Case Study**

A PyTorch implementation of a neural network that **learns to prune itself during training**. Instead of post-training pruning, the network uses learnable gate parameters with L1 regularization to dynamically identify and remove its own weakest connections.

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run training and evaluation (single script - primary deliverable)
python self_pruning_network.py

# OR run via modular package
python -m src.main

# (Optional) Start FastAPI inference server
pip install fastapi uvicorn python-multipart pillow
uvicorn src.api:app --reload --port 8000
```

## Project Structure

```
project/
|
├── self_pruning_network.py        # PRIMARY: Single well-commented script (case study deliverable)
|
├── src/                            # BONUS: Modular refactored version
│   ├── config.py                   #   Configuration (seeds, device, paths)
│   ├── main.py                     #   Entry point for modular version
│   ├── api.py                      #   FastAPI inference server
│   ├── models/
│   │   ├── prunable_linear.py      #   Custom PrunableLinear layer
│   │   └── network.py              #   SelfPruningNetwork architecture
│   ├── training/
│   │   ├── trainer.py              #   Training loop with lambda warm-up
│   │   ├── loss.py                 #   Sparsity regularization loss
│   │   └── evaluate.py             #   Test accuracy evaluation
│   ├── data/
│   │   └── loader.py               #   CIFAR-10 data loading
│   └── utils/
│       └── visualization.py        #   Plotting functions
|
├── outputs/                        # Generated after training
│   ├── results.json
│   ├── best_model.pth
│   ├── gate_distribution.png
│   └── training_curves.png
|
├── REPORT.md
├── requirements.txt
└── README.md
```

## Key Features

- **Custom `PrunableLinear` Layer** - Gated weights with full gradient flow
- **L1 Sparsity Regularization** - Drives unnecessary gates to zero
- **Lambda Warm-Up** - Prevents model collapse at high lambda values
- **Dual Threshold Analysis** - Sparsity at `1e-2` and `1e-3`
- **Parameter Efficiency Tracking** - Total vs effective params
- **Reproducibility** - Fixed seeds (`torch.manual_seed(42)`)
- **CUDA-Aware** - Automatic GPU detection
- **FastAPI API** - REST inference endpoints (bonus)

## Results Preview

| Lambda | Accuracy | Sparsity | Reduction |
|--------|----------|----------|-----------|
| 0      | ~88%     | ~0%      | 0%        |
| 1e-4   | ~87%     | ~10%     | ~4%       |
| 1e-3   | ~85%     | ~50%     | ~30%      |
| 5e-3   | ~78%     | ~80%     | ~60%      |

> See [REPORT.md](REPORT.md) for full analysis.

## Requirements

- Python 3.10+
- PyTorch >= 2.0
- torchvision, matplotlib, numpy
