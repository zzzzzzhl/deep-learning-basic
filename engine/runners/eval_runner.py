import torch
from datasets.dataloader import select_test_loader
from .base_runner import BaseRunner


class EvalRunner(BaseRunner):
    """
        执行测试集评测并汇总指标
    """

    def __init__(self, task, device, data_manager, *,
                 config = None, checkpoint_path = None,
                 callback_manager = None):
        super().__init__(task, device, data_manager, callback_manager = callback_manager)
        self.config = config
        self.checkpoint_path = checkpoint_path

    @torch.no_grad()
    def evaluate(self, mode, index, batch_indices):
        test_loader = self.data_manager.get("test")
        dataloader = select_test_loader(test_loader, mode, index, batch_indices)
        self.task.eval()
        with self._session("eval", dataloader):
            self.task.on_test_start()
            self.callback_manager.call("on_test_begin", self)

            for index, batch in enumerate(dataloader):
                with self._batch_context(index, batch):
                    self.task.test_step(self.batch)

            results = self.task.on_test_end()
            self.data_store.set("test_metrics", results, "history")
            self._end("on_test_end")
        return results
