from torch import optim
from core.register import OPTIMIZERS

OPTIMIZERS.register("Adam")(optim.Adam)
OPTIMIZERS.register("AdamW")(optim.AdamW)
OPTIMIZERS.register("SGD")(optim.SGD)