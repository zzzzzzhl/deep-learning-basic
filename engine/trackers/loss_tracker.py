class LossTracker:
    """
        按批次统计总损失和各项子损失
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.total_losses = {}
        self.num_batches = 0

    def update(self, result):
        """
            接收单个损失或损失字典，保留主损失的计算图用于反向传播
        """
        losses = result if isinstance(result, dict) else {"loss": result}

        if "loss" not in losses:
            raise ValueError("损失字典需要包含主损失 loss")

        for name, value in losses.items():
            self.total_losses.setdefault(name, 0)
            self.total_losses[name] += value.detach()

        self.num_batches += 1
        return losses

    def compute(self):
        """
            按实际处理的批次数计算平均损失
        """
        if self.num_batches == 0:
            raise ValueError("没有可用于计算平均损失的批次")

        averages = {}
        for name, value in self.total_losses.items():
            averages[name] = value.item() / self.num_batches
        return averages
