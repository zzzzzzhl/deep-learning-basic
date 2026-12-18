from contextlib import contextmanager

from callbacks import CallbackManager
from datasets import SamplePlan
from utils import get_device, move_to_device


class BaseRunner:
    """
        训练和评测共用的任务、设备、回调和权重加载逻辑
    """

    def __init__(self, task, device, callbacks = None,
                 callback_manager = None):
        if callback_manager is None:
            callback_manager = CallbackManager(callbacks)
        elif callbacks is not None:
            raise ValueError("callbacks 和 callback_manager 只需传入一个")

        self.device = get_device(device)
        self.task = task
        self.callback_manager = callback_manager
        self.epoch = None
        self.raw_batch = None
        self.batch = None
        self.sample_plan = SamplePlan({})
        self.samples = {}

    @property
    def callbacks(self):
        return self.callback_manager.callbacks

    @callbacks.setter
    def callbacks(self, callbacks):
        self.callback_manager.callbacks = callbacks

    def _move_batch(self, batch):
        return move_to_device(batch, self.device)

    @contextmanager
    def _session(self, stage, loader, val_loader = None):
        """
            任务和回调独立运行，共用当前阶段的样本调度
        """
        with self.task.session(stage), self.callback_manager.session(self):
            configs = self.task.sample_configs
            for callback in self.callbacks:
                configs.update(getattr(callback, "sample_configs", {}))

            previous_plan = self.sample_plan
            self.sample_plan = SamplePlan(configs, loader, val_loader)
            try:
                yield
            finally:
                self.sample_plan = previous_plan

    @contextmanager
    def _sample_context(self, samples):
        """
            在一次前向计算中为所有请求提供选中的样本
        """
        if not samples:
            yield
            return

        self.samples = samples
        try:
            with self.task.sample_context(samples, self.epoch):
                self.callback_manager.call("on_sample_begin", self)
                yield
                self.callback_manager.call("on_sample_end", self)
        finally:
            self.samples = {}

    def _end(self, event):
        self.task.flush_samples(event)
        self.callback_manager.call(event, self)

    @contextmanager
    def _batch_context(self, index, batch):
        """
            回调可以读取原始批次和设备上的批次，批次结束后释放引用
        """
        self.batch_index = index
        self.raw_batch = batch
        try:
            self.batch = self._move_batch(batch)
            self.callback_manager.call("on_batch_begin", self)
            samples = self.sample_plan.select(batch, index)
            with self._sample_context(samples):
                yield
            self._end("on_batch_end")
        finally:
            self.raw_batch = None
            self.batch = None
