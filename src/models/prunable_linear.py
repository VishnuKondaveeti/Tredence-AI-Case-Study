import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class PrunableLinear(nn.Module):

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features))
        self.gate_scores = nn.Parameter(torch.empty(out_features, in_features))

        self._initialize_parameters()

    def _initialize_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))
        fan_in = self.in_features
        bound = 1 / np.sqrt(fan_in)
        nn.init.uniform_(self.bias, -bound, bound)
        nn.init.constant_(self.gate_scores, 2.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gates = torch.sigmoid(self.gate_scores)
        pruned_weights = self.weight * gates
        return F.linear(x, pruned_weights, self.bias)

    def get_gates(self) -> torch.Tensor:
        return torch.sigmoid(self.gate_scores).detach()

    def get_num_active_params(self, threshold: float = 1e-2) -> tuple:
        gates = torch.sigmoid(self.gate_scores).detach()
        total = gates.numel()
        active = (gates >= threshold).sum().item()
        return active, total

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, gated=True"
