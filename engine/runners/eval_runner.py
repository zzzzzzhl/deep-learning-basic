import torch
from .base_runner import BaseRunner


class EvalRunner(BaseRunner):
    """
        执行测试集评测并汇总指标
    """

    def __init__(self, task, device, callbacks = None,
                 config = None, checkpoint_path = None,
                 callback_manager = None):
        super().__init__(
            task, device, callbacks = callbacks,
            callback_manager = callback_manager
        )
        self.config = config
        self.checkpoint_path = checkpoint_path

    def load_checkpoint(self, path):
        self.task.load_checkpoint(path, self.device)
        self.checkpoint_path = path

    @torch.inference_mode()
    def evaluate(self, dataloader):
        self.dataloader = dataloader
        self.results = None
        self.task.eval()
        with self._session("eval", dataloader):
            self.task.on_test_start()
            self.callback_manager.call("on_test_begin", self)

            for index, batch in enumerate(dataloader):
                with self._batch_context(index, batch):
                    self.task.test_step(self.batch)

            self.results = self.task.on_test_end()
            self._end("on_test_end")
        return self.results
