from abc import ABC, abstractmethod
from contextlib import contextmanager
from functools import cached_property

import torch
from torch import nn
from torch.utils._pytree import tree_map_only

from core import Config, TASKS
from monitoring.hooks import HookManager
from models.weights import load_checkpoint


class BaseTask(nn.Module, ABC):
    """
        基本的模型块，所有模型的基类，一个模型可以认为是一个工作
        @abstractmethod表示一个抽象类，需要继承实现了才能用
    """

    default_config = {}

    def __init__(self):
        super().__init__()
        self.on_data = None
        self.sample_positions = {}

    @classmethod
    def build(cls, config, model_manager, **kwargs):
        """
            从 task.type 选择任务类，直接调用具体任务类时使用该类
        """
        if cls is BaseTask:
            task_class = TASKS.get(config["task"]["type"])
            return task_class.build(config, model_manager, **kwargs)

        model = model_manager.get()
        config.update(Config.merge_config(cls.default_config, config))

        params = cls._build_params(config)
        params.update(kwargs)
        task = cls(model, **params)
        task.model_name, = model_manager.models
        return task

    @classmethod
    def _build_params(cls, config):
        return {}

    @cached_property
    def hook_manager(self):
        """按需创建，手动注册和实验配置共用同一个钩子管理器。"""
        return HookManager()

    @abstractmethod
    def forward(self, *args, **kwargs):
        pass

    @abstractmethod
    def forward_batch(self, batch):
        """
            由具体任务解析完整批次，执行一次前向传播并返回预测结果
        """
        pass

    def get_batch_size(self, batch):
        """
            默认按批次的首维统计样本数，复合批次由具体任务解析
        """
        return len(batch)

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
        return self.hook_manager.register(name, module, hook, stage = stage, layer = layer)

    @contextmanager
    def session(self, stage = None, *, on_data = None):
        """
            在当前阶段挂载钩子，结束后解除数据回调

            @param on_data 接收批次数据的回调，例如 on_data(predictions = predictions)
        """
        with self.hook_manager.session(stage):
            self.on_data = on_data
            try:
                yield
            finally:
                self.on_data = None

    def visualization_batch(self, batch):
        """
            返回用于展示的样本和可选标注，多输入任务可以指定展示哪一组数据
        """
        return batch, None

    def hook_step(self, batch):
        """
            选中的样本共用一次额外前向计算，不参与训练和指标累计
        """
        predictions = self.forward_batch(batch)
        self.record_batch(batch, predictions)

    def record_batch(self, batch, predictions, losses = None, results = None):
        """
            按钩子需求计算梯度和选中样本的预测，通过回调送出批次数据
        """
        manager = self.hook_manager
        if losses is None and self.sample_positions.get("losses"):
            losses = self.record_losses(self._compute_loss(predictions, batch))

        if manager.direct_gradients and manager.targets:
            targets = manager.compute_targets(predictions, batch, losses, self._hook_targets)
            manager.collect_gradients(targets, retain_graph = self.training)

        if self.on_data is not None:
            self.on_data(predictions = predictions)
            positions = self.sample_positions.get("prediction")
            if positions:
                if results is None:
                    with torch.no_grad():
                        results = self.select_predictions(predictions, sorted(positions))
                self.on_data(selected_predictions = results)

    def _compute_loss(self, predictions, batch):
        """独立采集需要额外计算损失时，由任务提供具体算法。"""
        raise NotImplementedError("当前任务未定义损失计算")

    def loss_dict(self, losses):
        if torch.is_tensor(losses):
            return {"loss": losses}
        return losses

    def record_losses(self, losses):
        """
            统一标量和多项损失，返回原张量供反向传播
        """
        losses = self.loss_dict(losses)
        if self.on_data is not None:
            self.on_data(losses = losses)
        return losses

    def _hook_targets(self, batch, predictions, names, losses):
        """
            具体任务根据本次预测结果提供需要求导的标量
        """
        if losses is None:
            losses = self.record_losses(self._compute_loss(predictions, batch))
        else:
            losses = self.loss_dict(losses)

        targets = {}
        for name in names:
            targets[name] = losses[name]
        return targets

    def select_predictions(self, predictions, positions):
        """
            保留选中位置的预测结构，需要解码或后处理的任务可重写
        """
        selected = {}
        for position in positions:
            selected[position] = tree_map_only(
                torch.Tensor, lambda value: value[position].to("cpu", copy = True), predictions
            )
        return selected
