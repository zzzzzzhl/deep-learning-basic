import torch
from weights import load_checkpoint
from utils import move_to_device

class BaseEvaluator:
    """
        评测的基类
    """

    def __init__(self, task, device):
        self.task = task.to(device)
        self.device = device

    def load_checkpoint(self, path):
        checkpoint = load_checkpoint(path, self.device)
        self.task.load_state_dict(checkpoint["task"])
        
    @torch.inference_mode()
    def evaluate(self, dataloader):
        self.task.eval()
        self.task.on_test_start()

        for batch in dataloader:
            batch = move_to_device(batch, self.device)
            self.task.test_step(batch)

        return self.task.on_test_end()
