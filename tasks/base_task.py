from abc import ABC, abstractmethod
from contextlib import contextmanager
from functools import cached_property

import torch
from torch import nn
from torch.utils._pytree import tree_map_only

from core import DataStore
from models.weights import load_checkpoint
from .hooks import Hook, HookManager, resolve_layers


class BaseTask(nn.Module, ABC):
    """
        基本的模型块，所有模型的基类，一个模型可以认为是一个工作
        @abstractmethod表示一个抽象类，需要继承实现了才能用
    """

    def __init__(self):
        super().__init__()
        self.hook_manager = HookManager()
        self.requests = {}

    @cached_property
    def data_store(self):
        """单独运行任务时按需创建，实验中由 Experiment 提供。"""
        return DataStore()

    @abstractmethod
    def forward(self, *args, **kwargs):
        pass

    @abstractmethod
    def forward_batch(self, batch):
        """
            由具体任务解析完整批次，执行一次前向传播并返回预测结果
        """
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
        return self.hook_manager.sample_configs

    def visualization_batch(self, batch):
        """
            返回用于展示的样本和可选标注，多输入任务可以指定展示哪一组数据
        """
        return batch, None

    @contextmanager
    def sample_context(self, samples, epoch):
        """
            钩子只采集中间层数据，预测与损失来自当前任务的正常计算
        """
        self.requests = samples
        try:
            with self.hook_manager.capture(samples, direct_gradients = not self.training) as outputs:
                with torch.set_grad_enabled(self.training or bool(self.hook_manager.targets)):
                    yield

            self._store_samples(samples, outputs, epoch)
        finally:
            self.requests = {}

    def hook_step(self, batch, samples, epoch = None):
        """
            固定样本共用一次前向计算，不参与训练和指标累计
        """
        with self.evaluation_mode(), self.sample_context(samples, epoch):
            predictions = self.forward_batch(batch)
            self.record_batch(batch, predictions)

    def record_batch(self, batch, predictions, losses = None, results = None):
        """
            复用当前批次的预测和损失，只有额外请求的求导目标才单独求梯度
        """
        store = self.data_store
        store.set("predictions", tree_map_only(torch.Tensor, torch.Tensor.detach, predictions))
        manager = self.hook_manager
        names = manager.targets if manager.direct_gradients else []

        if losses is None and self._requested("losses"):
            losses = self.record_losses(self._compute_loss(predictions, batch))

        if names:
            targets = self._hook_targets(batch, predictions, names, losses)
            manager.collect_gradients(targets, retain_graph = self.training)

        positions = self._requested("prediction")
        if positions:
            if results is None:
                results = self.select_predictions(store.get("predictions"), positions)
            store.set("selected_predictions", results)

    def _compute_loss(self, predictions, batch):
        """独立采集需要额外计算损失时，由任务提供具体算法。"""
        raise NotImplementedError("当前任务未定义损失计算")

    def loss_dict(self, losses):
        if torch.is_tensor(losses):
            return {"loss": losses}
        return losses

    def record_losses(self, losses):
        """
            统一标量和多项损失，存储时脱离计算图，返回原张量供反向传播
        """
        losses = self.loss_dict(losses)
        self.data_store.set("losses", tree_map_only(torch.Tensor, torch.Tensor.detach, losses))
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

    def _requested(self, key):
        positions = set()
        for name, samples in self.requests.items():
            if key in self.sample_configs[name]["requires"]:
                positions.update(samples)
        return sorted(positions)

    def _store_samples(self, samples, outputs, epoch):
        """
            按请求和样本索引关联数据，多个使用者复用同一份特征和梯度
        """
        store = self.data_store
        for name, selected in samples.items():
            config = self.sample_configs[name]
            for position, (index, image, target) in selected.items():
                data = self.hook_manager.sample_data(config, position, outputs)
                data["image"] = image
                data["target"] = target
                for key in config["requires"]:
                    if key == "prediction":
                        data[key] = store.get("selected_predictions")[position]
                    elif key not in data:
                        data[key] = store.get(key, default = {})

                record = {"index": index, "epoch": epoch, "split": config["split"], "data": data}
                store.append(name, record, scope = config["scope"], until = config["event"])
