import torch
import torch.nn as nn

from src.models.prunable_linear import PrunableLinear


class SelfPruningNetwork(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.1),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.3),
        )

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
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def get_all_gates(self) -> torch.Tensor:
        all_gates = []
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                gates = torch.sigmoid(module.gate_scores)
                all_gates.append(gates.view(-1))
        return torch.cat(all_gates)

    def compute_sparsity(self, threshold: float = 1e-2) -> float:
        all_gates = []
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                all_gates.append(module.get_gates().view(-1))
        all_gates = torch.cat(all_gates)
        pruned = (all_gates < threshold).sum().item()
        total = all_gates.numel()
        return (pruned / total) * 100.0

    def get_parameter_summary(self, threshold: float = 1e-2) -> dict:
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
