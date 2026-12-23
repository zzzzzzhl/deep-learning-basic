import torch

from core import Config
from datasets.dataloader import select_test_loader
from .base_runner import BaseRunner


class EvalRunner(BaseRunner):
    """
        执行测试集评测并汇总指标
    """

    def __init__(self, task, device, data_manager, *,
                 config = None, checkpoint_path = None,
                 monitor = None):
        super().__init__(task, device, data_manager, monitor = monitor)
        self.config = config
        self.checkpoint_path = checkpoint_path

    @classmethod
    def build(cls, config, **kwargs):
        """
            默认评测整个测试集，独立评测时指定权重路径
        """
        defaults = {
            "checkpoint_path": None,
            "mode": "all",
            "index": 0,
            "batch_indices": None
        }
        config["evaluator"] = Config.merge_config(defaults, config.get("evaluator") or {})
        return cls(config = config, **kwargs)

    @torch.no_grad()
    def evaluate(self, mode = None, index = None, batch_indices = None):
        if mode is None:
            settings = self.config["evaluator"]
            mode = settings["mode"]
            if index is None and batch_indices is None:
                batch_indices = settings["batch_indices"]
        if index is None:
            index = self.config["evaluator"]["index"]

        test_loader = self.data_manager.get("test")
        dataloader = select_test_loader(test_loader, mode, index, batch_indices)
        self.task.eval()
        with self.monitor.session(self, "eval", dataloader):
            self.task.on_test_start()
            self.monitor.emit("on_test_begin", self)

            for index, batch in enumerate(dataloader):
                with self._batch_context(index, batch):
                    self.task.test_step(self.batch)

            results = self.task.on_test_end()
            self.monitor.emit("on_test_end", self, test_metrics = results)
        return results
