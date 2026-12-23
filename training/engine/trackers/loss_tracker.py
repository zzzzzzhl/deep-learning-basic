class LossTracker:
    """
        按样本数加权统计总损失和各项子损失
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.total_losses = {}
        self.num_samples = 0

    def update(self, losses, batch_size):
        """
            将批次平均损失还原为损失总和，统计过程不参与反向传播
        """
        for name, value in losses.items():
            self.total_losses.setdefault(name, 0)
            self.total_losses[name] += value.detach().float() * batch_size

        self.num_samples += batch_size

    def compute(self):
        """
            按实际处理的样本数计算平均损失
        """
        if self.num_samples == 0:
            raise ValueError("没有可用于计算平均损失的样本")

        averages = {}
        for name, value in self.total_losses.items():
            averages[name] = value.item() / self.num_samples
        return averages
