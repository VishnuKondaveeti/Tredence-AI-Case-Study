import torch
from src.models.network import SelfPruningNetwork


def compute_sparsity_loss(model: SelfPruningNetwork) -> torch.Tensor:
    all_gates = model.get_all_gates()
    return all_gates.mean()
