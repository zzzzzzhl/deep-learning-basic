from contextlib import contextmanager

from core import Config
from monitoring import MonitoringManager
from utils import get_device, move_to_device, set_cpu_threads


class BaseRunner:
    """
        训练和评测共用的任务、设备、回调和样本调度逻辑
    """

    def __init__(self, task, device, data_manager, *, monitor = None):
        self.device = get_device(device)
        self.task = task
        self.data_manager = data_manager
        self.monitor = monitor if monitor is not None else MonitoringManager(task.hook_manager)
        self.epoch = None
        self.raw_batch = None
        self.batch = None
        self.samples = {}

    @staticmethod
    def setup_device(config, num_workers):
        """
            模型构建前设置运行设备和线程数，将实际生效的参数写回实验配置
        """
        defaults = {
            "device": "auto",
            "cpu_threads": "auto",
            "interop_threads": "auto"
        }
        trainer = Config.merge_config(defaults, config.get("trainer") or {})
        trainer["cpu_threads"], trainer["interop_threads"] = set_cpu_threads(
            trainer["cpu_threads"], trainer["interop_threads"], num_workers
        )
        config["trainer"] = trainer
        return get_device(trainer["device"])

    @contextmanager
    def _batch_context(self, index, batch):
        """
            回调可读取原始批次和设备上的批次，结束后释放引用
        """
        self.batch_index = index
        self.raw_batch = batch
        try:
            self.batch = self._move_batch(batch)
            with self.monitor.batch(self):
                yield
        finally:
            self.raw_batch = None
            self.batch = None

    def _move_batch(self, batch):
        return move_to_device(batch, self.device)
