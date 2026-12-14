from torch import nn

from core.register import LOSSES

LOSSES.register("CrossEntropyLoss")(nn.CrossEntropyLoss)
LOSSES.register("MSELoss")(nn.MSELoss)
LOSSES.register("L1Loss")(nn.L1Loss)
