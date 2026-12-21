from contextlib import contextmanager

from callbacks import CallbackManager
from utils import get_device, move_to_device
from .samples import SamplePlan


class BaseRunner:
    """
        训练和评测共用的任务、设备、回调和样本调度逻辑
    """

    def __init__(self, task, device, data_manager, *, callback_manager = None):
        if callback_manager is None:
            callback_manager = CallbackManager()

        self.device = get_device(device)
        self.task = task
        self.data_store = task.data_store
        self.data_manager = data_manager
        self.callback_manager = callback_manager
        self.epoch = None
        self.raw_batch = None
        self.batch = None
        self.sample_plan = SamplePlan({})
        self.samples = {}

    @contextmanager
    def _session(self, stage, loader, val_loader = None):
        """
            任务和回调独立运行，共用当前阶段的样本调度
        """
        with self.data_store.lifetime("temporary"), self.task.session(stage), self.callback_manager.session(self):
            previous_plan = self.sample_plan
            self.sample_plan = SamplePlan(
                self.task.sample_configs, loader, val_loader,
                visualization_batch = self.task.visualization_batch
            )
            try:
                yield
            finally:
                self.sample_plan = previous_plan

    @contextmanager
    def _batch_context(self, index, batch):
        """
            当前批次数据保留到所有批次回调结束
        """
        self.batch_index = index
        self.raw_batch = batch
        try:
            with self.data_store.lifetime("batch"):
                self.batch = self._move_batch(batch)
                self.callback_manager.call("on_batch_begin", self)
                samples = self.sample_plan.select(batch, index)
                if samples:
                    with self._sample_callbacks(samples), self.task.sample_context(samples, self.epoch):
                        yield
                else:
                    yield
                self._end("on_batch_end")
        finally:
            self.raw_batch = None
            self.batch = None

    @contextmanager
    def _sample_callbacks(self, samples):
        self.samples = samples
        try:
            self.callback_manager.call("on_sample_begin", self)
            yield
            self.callback_manager.call("on_sample_end", self)
        finally:
            self.samples = {}

    def _end(self, event):
        try:
            self.callback_manager.call(event, self)
        finally:
            self.data_store.release(event)

    def _move_batch(self, batch):
        return move_to_device(batch, self.device)
