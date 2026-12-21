import torch
from torch import nn


class AgentBehaviourClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden1 = nn.Linear(4, 6)
        self.hidden2 = nn.Linear(6, 4)
        self.output = nn.Linear(4, 1)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.hidden1(x))
        x = self.relu(self.hidden2(x))
        return self.output(x)  # logits bruts, forme (B, 1) : pas de sigmoïde ici


def count_trainable_parameters(model: nn.Module) -> int:
    # Scalaires des paramètres non gelés : les tenseurs sont comptés via numel.
    return sum(p.numel() for p in model.parameters() if p.requires_grad)