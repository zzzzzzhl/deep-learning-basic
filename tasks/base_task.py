from abc import ABC, abstractmethod
from contextlib import ExitStack, contextmanager
from torch import nn
from models.weights import load_checkpoint
from utils import move_to_device
from .hooks import Hook, HookManager, resolve_layers


class BaseTask(nn.Module, ABC):
    """
        基本的模型块，所有模型的基类，一个模型可以认为是一个工作
        @abstractmethod表示一个抽象类，需要继承实现了才能用
    """

    def __init__(self):
        super().__init__()
        self.hook_manager = HookManager()
        self.output_indices = []
        self.outputs = None

    @abstractmethod
    def forward(self, x):
        pass

    @abstractmethod
    def training_step(self, batch):
        pass

    @abstractmethod
    def validation_step(self, batch):
        pass

    def reset_metrics(self):
        """
            每轮验证开始前重置指标计数
        """
        pass

    def compute_metrics(self):
        """
            验证结束后计算各项指标，默认返回空字典
        """
        return {}

    def on_test_start(self):
        pass

    def test_step(self, batch):
        raise NotImplementedError

    def on_test_end(self):
        pass

    @contextmanager
    def evaluation_mode(self):
        """
            临时切换到评测模式，退出时恢复每个子模块原有的状态
        """
        states = {}
        for module in self.modules():
            states[module] = module.training
        try:
            self.eval()
            yield
        finally:
            for module, training in states.items():
                module.training = training

    def inference_step(self, inputs):
        """
            对输入样本执行推理，不计算损失或累计指标
        """
        self(inputs)

    def get_model(self, name = None):
        """
            单模型任务默认使用 model，多模型任务可以按子模块名称获取
        """
        if name is None or name == getattr(self, "model_name", None):
            return getattr(self, "model", self)
        return self.get_submodule(name)

    def load_checkpoint(self, path, device = "cpu"):
        """
            恢复任务参数，返回断点供训练流程恢复优化器和调度器
        """
        checkpoint = load_checkpoint(path, device)
        self.load_state_dict(checkpoint["task"])
        return checkpoint

    def register_hook(self, name, hook, model = None, layer = None, stage = None):
        """
            指定阶段时先登记，未指定阶段时直接挂载
            layer 为空时挂载整个模型，传入路径或路径列表时挂载指定层
            梯度钩子使用参数路径，多层共用同一个注册名称
        """
        if model is None:
            model = getattr(hook, "model_name", None)
        module = self.get_model(model)
        if layer is not None:
            gradient = isinstance(hook, Hook) and hook.event == "gradient"
            module = resolve_layers(module, layer, gradient)

        return self.hook_manager.register(name, module, hook, stage = stage)

    def session(self, stage = None):
        """
            进入时挂载当前阶段的钩子，退出时释放挂载句柄
        """
        return self.hook_manager.session(stage)

    @property
    def sample_configs(self):
        configs = {}
        for name, hook in self.hook_manager.sample_hooks():
            configs[name] = hook.sample_config
        return configs

    @contextmanager
    def sample_context(self, samples, epoch):
        """
            单次前向计算只采集当前选中的样本
        """
        try:
            with ExitStack() as stack:
                for name, hook in self.hook_manager.sample_hooks():
                    if name in samples:
                        stack.enter_context(hook.capture(samples[name], epoch))
                yield
        finally:
            self.clear_outputs()

    def flush_samples(self, event):
        for _, hook in self.hook_manager.sample_hooks():
            hook.flush(event)

    def prepare_outputs(self, positions):
        """
            记录本次需要保留预测结果的批内位置
        """
        self.output_indices = sorted(positions)
        self.outputs = None

    def get_prediction(self, position):
        """
            按批内位置提供一个样本的预测结果
        """
        if self.outputs is None:
            raise ValueError("当前任务没有提供可视化所需的预测结果")
        return move_to_device(self.outputs[position], "cpu")

    def clear_outputs(self):
        self.output_indices = []
        self.outputs = None
