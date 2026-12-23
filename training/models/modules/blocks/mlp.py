from torch import nn
from core import MODULES
from ..builder import build_activation


"""
—————————————————————————————————————————— 多层感知机 ——————————————————————————————————————————
"""

@MODULES.register("MLP")
class MLP(nn.Module):
    def __init__(self, embed_dim, hidden_dim, activation, dropout):
        super().__init__()

        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.activation = build_activation(activation)
        self.fc2 = nn.Linear(hidden_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.fc1(x)
        x = self.activation(x)
        x = self.dropout(x)

        x = self.fc2(x)
        x = self.dropout(x)

        return x
