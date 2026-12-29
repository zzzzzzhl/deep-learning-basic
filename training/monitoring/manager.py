from contextlib import contextmanager, nullcontext
from functools import partial
from pathlib import Path

import torch
from torch.utils._pytree import tree_map_only

from core import builder
from utils import move_to_device
from .callbacks import CallbackManager, LossCallback
from .callbacks.factory import callback_actions
from .config import build_monitoring_config
from .providers import process_forward
from .renderer import render_queue
from .runtime_store import RuntimeStore
from .sampling import SamplePlan


"""
—————————————————————————————————————————— 监控管理 ——————————————————————————————————————————
"""

class MonitoringManager:
    """
        按事件接收任务和运行器的数据，统一管理采集、回调和绘图
    """

    config_key = None

    def __init__(self, hook_manager, callback_manager = None):
        self.hook_manager = hook_manager
        self.store = RuntimeStore()
        # 单独运行 Runner 时保留损失统计，不创建日志和权重文件
        if callback_manager is None:
            callback_manager = CallbackManager({"loss": LossCallback()})
        self.callback_manager = callback_manager
        self.config = None
        self.directory = None
        self.stage = None
        self._hooks = {}
        self._events = {}
        self._captures = {}
        self.sample_plan = None
        self._extra = {}
        self._offsets = {}
        self._submit_drawing = None
        self._drawings = {}
        self._drawing_params = {}
        self._task_requires = {}

    @classmethod
    def build(cls, config, *, task, directory = None):
        """
            训练和评测共用同一份钩子配置，进入阶段时再挂载到模型层
        """
        settings = build_monitoring_config(config)
        hook_manager = builder.build_hook_manager(settings, task.hook_manager)
        callback_manager = builder.build_callback_manager(settings)

        manager = cls(hook_manager, callback_manager)
        manager.config = settings
        manager.directory = Path(directory) if directory is not None else None
        return manager

    def prepare(self, stage, task, data_manager):
        """
            按当前模型和数据集准备钩子、回调与绘图参数
        """
        self.stage = stage
        self._hooks.clear()
        self._events.clear()
        self._captures.clear()
        self._drawings.clear()
        self._drawing_params.clear()
        self._task_requires.clear()

        if self.config is None:
            # 单独使用 Runner 时，手动注册的回调沿用相同的事件调度
            for name, callback in self.callback_manager.items.items():
                for action in callback_actions(callback, stage, {}):
                    self._add_action(name, action)
            return

        self.hook_manager.prepare(stage, task.get_model)
        self.callback_manager.prepare(stage, directory = self.directory)
        for name, monitor in self.config["monitors"][stage].items():
            if "hook" in monitor:
                hook = monitor["hook"]
                self._hooks[name] = hook
                if "samples" in hook:
                    self._captures[name] = hook

            for action in monitor.get("callback", ()):
                self._add_action(name, action)
                if "capture" in action:
                    self._captures[name] = action["capture"]
                if "requires" in action:
                    self._prepare_drawing(name, action, data_manager)

    def _add_action(self, name, action):
        event = action["event"]
        self._events.setdefault(event, []).append((name, action))

    @contextmanager
    def session(self, runner, stage, loader, val_loader = None):
        """
            阶段结束时释放采集数据，训练历史保留给后续评测
        """
        self.prepare(stage, runner.task, runner.data_manager)
        if stage == "train":
            self.store.clear("history")

        try:
            self._source = "train" if stage == "train" else "test"
            loaders = {self._source: loader, "val": val_loader}
            self.sample_plan = self._prepare_samples(loaders, runner.task.visualization_batch)
            with render_queue() as submit, runner.task.session(stage, on_data = self.record_batch):
                self._submit_drawing = submit
                with self._activate_functions("batch", runner.epoch):
                    try:
                        yield
                    finally:
                        self._call_callbacks("on_cleanup", runner)
        finally:
            self._submit_drawing = None
            self.sample_plan = None
            self._offsets.clear()
            self.store.clear("temporary")
            self.store.clear("pending")

    def _activate_functions(self, phase, epoch):
        """
            根据执行场景和轮次选择各层的函数，手动注册的函数默认随正常批次执行
        """
        active = set()
        for layer, name in self.hook_manager.functions:
            function = self._hooks.get(name, {})
            if function.get("phase", "batch") != phase:
                continue
            if epoch is not None and epoch % function.get("interval", 1) != 0:
                continue
            active.add((layer, name))

        return self.hook_manager.activate(active)

    @contextmanager
    def lifetime(self, scope):
        try:
            yield
        finally:
            self.store.clear(scope)

    @contextmanager
    def epoch(self, runner, epochs):
        with self.lifetime("epoch"), self._activate_functions("batch", runner.epoch):
            active = set()
            for name, capture in self._captures.items():
                if capture["event"] == "on_train_end":
                    if runner.epoch == epochs:
                        active.add(name)
                elif runner.epoch % capture["interval"] == 0:
                    active.add(name)
            self.sample_plan.reset(active)
            self.emit("on_epoch_begin", runner)
            yield

    @contextmanager
    def batch(self, runner):
        with self.lifetime("batch"):
            self.emit("on_batch_begin", runner)
            with self._capture_batch(runner, runner.raw_batch, runner.batch_index, self._source):
                yield
            self.emit("on_batch_end", runner)

    @contextmanager
    def validation_batch(self, runner, batch, index):
        """
            仅在实际验证时复用验证批次，不额外启动验证
        """
        with self.lifetime("batch"), self._activate_functions("val", runner.epoch):
            with self._capture_batch(runner, batch, index, "val"):
                yield
            if "on_batch_end" in self._offsets:
                with self._sample_records("on_batch_end"):
                    self._call_callbacks("on_batch_end", runner, drawings_only = True)

    @contextmanager
    def _capture_batch(self, runner, batch, index, source):
        selected = self.sample_plan.select(batch, index, source)
        reuse = {}
        extra = {}
        for name, samples in selected.items():
            if self._captures[name]["forward_mode"] == "reuse":
                reuse[name] = samples
            else:
                extra[name] = samples

        if reuse:
            with self.sample_context(runner, reuse):
                yield
        else:
            yield

        if extra:
            with _extra_rng(runner.device):
                self._run_extra_batch(runner, batch, extra)

    def get_data(self, name, scope = "batch", default = None):
        return self.store.get(name, scope, default)

    def record_batch(self, **values):
        """
            只保存脱离计算图的批次结果，原张量继续参与反向传播
        """
        for name, value in values.items():
            self.store.set(name, tree_map_only(torch.Tensor, torch.Tensor.detach, value))

    def emit(self, event, runner, **values):
        """
            先保存当前事件的结果，再让所有回调读取同一份数据
        """
        if event == "on_epoch_end":
            # 先汇总本轮统计，再统一写入历史，供日志、权重保存和绘图读取
            self._call_callbacks("on_epoch_collect", runner, results = values)
            for name, value in values.items():
                self.store.set(name, value, "epoch")
                self.store.append(name, value, step = runner.epoch)
        elif event == "on_test_end":
            for name, value in values.items():
                self.store.set(name, value, "history")
        elif values:
            self.record_batch(**values)

        if event in self._extra:
            with _extra_rng(runner.device):
                for batch, samples in self.sample_plan.extra_batches(self._extra[event]):
                    self._run_extra_batch(runner, batch, samples)

        with self._sample_records(event):
            if event == "on_epoch_end" and "on_best_val_loss" in self._events:
                val = values.get("val_losses")
                if val and val["loss"] < runner.best_val_loss:
                    runner.best_val_loss = val["loss"]
                    self._call_callbacks("on_best_val_loss", runner)
            self._call_callbacks(event, runner)

    def _call_callbacks(self, event, runner, *, drawings_only = False, results = None):
        """
            同一事件可触发多个回调，逐项判断间隔并调用指定方法
        """
        for name, action in self._events.get(event, ()):
            if runner.epoch is not None and runner.epoch % action["interval"] != 0:
                continue

            if name in self._drawings:
                self._render(name, action)
            elif not drawings_only:
                result = self.callback_manager.call(name, action["func"], runner)
                if results is not None and result is not None:
                    results.update(result)

    @contextmanager
    def sample_context(self, runner, samples, variant = None):
        """
            一次前向同时采集多个请求，采集完成后再通知样本回调
        """
        runner.samples = samples
        task = runner.task
        try:
            self.emit("on_sample_begin", runner)
            self._track_samples(samples, task.sample_positions)
            with self._capture_hooks(samples) as outputs, self._forward_providers(task, samples) as prepared:
                yield

            self._store_samples(samples, outputs, prepared, runner.epoch, variant)
            self.emit("on_sample_end", runner)
        finally:
            task.sample_positions.clear()
            runner.samples = {}

    def _capture_hooks(self, samples):
        """只将需要网络层输出的请求交给 HookManager。"""
        selected = {}
        for name, positions in samples.items():
            if name in self._hooks:
                selected[name] = positions

        if not selected:
            return nullcontext({})
        return self.hook_manager.capture(selected)

    @contextmanager
    def _forward_providers(self, task, samples):
        """仅在选中的批次接入同步转换头，求导完成后只保留各个样本的转换结果。"""
        requests = []
        for name, positions in samples.items():
            action = self._drawings.get(name, {})
            for group, provider in enumerate(action.get("graph_providers", ())):
                params = self.callback_manager.get(name).params
                requests.append((name, group, provider, params, positions))

        prepared = {}

        def process(task, batch, predictions, losses):
            prepared.update(process_forward(
                task, batch, predictions, losses, requests, self.hook_manager.layer_outputs
            ))

        previous = task.on_forward
        if requests:
            task.on_forward = process
        try:
            with torch.set_grad_enabled(task.training or bool(requests)):
                yield prepared
        finally:
            task.on_forward = previous

    def _prepare_samples(self, loaders, visualization_batch):
        """
            按批次选样或按指定事件单独读取数据，是否缓存由 fixed 控制
        """
        self._extra.clear()
        extra = set()
        immediate = set()
        samples = {}
        for name, capture in self._captures.items():
            sample = capture["samples"]
            samples[name] = sample
            if capture["forward_mode"] == "extra" and capture["event"] != "on_batch_end":
                self._extra.setdefault(capture["event"], set()).add(name)
                extra.add(name)
                continue

            render = self._drawings.get(name, capture)
            if render["event"] == "on_batch_end" and capture["interval"] % render["interval"] == 0:
                if sample["scope"] in ("temporary", "batch"):
                    immediate.add(name)

        return SamplePlan(samples, loaders, extra, visualization_batch, immediate)

    def _run_extra_batch(self, runner, batch, samples):
        """
            单独推理不更新权重，保留正常批次的损失和预测结果
        """
        keep = [name for name in samples if self._captures[name]["samples"]["scope"] == "batch"]
        with self.store.isolate("batch", keep), runner.task.evaluation_mode():
            batch = move_to_device(batch, runner.device)
            with self._activate_functions("extra", runner.epoch):
                for variant, inputs, selected in self.sample_plan.input_batches(runner.task, batch, samples):
                    with self.sample_context(runner, selected, variant):
                        runner.task.hook_step(inputs)

    def _store_samples(self, samples, outputs, prepared, epoch, variant):
        """
            按请求和样本索引关联数据，多个使用者复用同一份特征和梯度
        """
        store = self.store
        for name, selected in samples.items():
            sample = self._captures[name]["samples"]
            reference = self._drawings.get(name, {}).get("reference")
            for position, (index, value, target) in selected.items():
                data = {}
                if name in self._hooks:
                    data = self.hook_manager.sample_data(name, position, outputs)
                if reference is not None:
                    # 只取本次前向、同一批内位置的结果，避免跨轮次或跨样本配错。
                    if position not in prepared.get(reference, {}):
                        raise ValueError(f"{name} 需要 {reference} 同次前向的样本 {index}，请检查触发时机和样本范围")
                    data["provided"] = prepared[reference][position]
                data["sample"] = value
                data["target"] = target
                for key in self._task_requires.get(name, ()):
                    if key == "prediction":
                        data[key] = store.get("selected_predictions")[position]
                    elif key not in data:
                        data[key] = store.get(key, default = {})

                record = {"index": index, "epoch": epoch, "data_source": sample["data_source"], "data": data}
                if variant is not None:
                    record["variant"] = variant
                store.append(name, record, scope = sample["scope"])
                # 只保留记录的引用，绘制后释放，不重复拷贝特征和梯度
                if name in self._drawings:
                    store.append(name, record, scope = "pending")

    def _track_samples(self, samples, positions):
        """
            按已有数据字段汇总本批次所需位置，记录跨批次事件的起始位置
        """
        for name, selected in samples.items():
            for field in self._task_requires.get(name, ()):
                positions.setdefault(field, set()).update(selected)

            event = self._captures[name]["event"]
            pending = self._offsets.setdefault(event, {})
            if name not in pending:
                scope = self._captures[name]["samples"]["scope"]
                records = self.store.get(name, scope, [])
                pending[name] = (scope, len(records))

    @contextmanager
    def _sample_records(self, event):
        """
            让所有回调共享本次新增的样本，结束后只清理当前事件的临时记录
        """
        pending = self._offsets.pop(event, {})
        try:
            for name, (scope, start) in pending.items():
                if scope != "temporary":
                    records = self.store.get(name, scope, [])
                    self.store.set(name, records[start:], "temporary")

            yield
        finally:
            for name in pending:
                self.store.clear("temporary", name)

    def _prepare_drawing(self, name, action, data_manager):
        """
            只向任务请求样本和钩子未提供的字段，每次进入阶段重新读取数据集参数
        """
        self._drawings[name] = action
        source = "train" if self.stage == "train" else "test"
        if name in self._captures:
            source = self._captures[name]["samples"]["data_source"]
            keys = set(action["requires"]) - {"sample", "target", "provided"}
            if name in self._hooks:
                keys.difference_update(self.hook_manager.capture_fields(self.stage, name))
            self._task_requires[name] = keys

        callback = self.callback_manager.get(name)
        params = {}
        for key in action["dataset_params"]:
            if key not in callback.params:
                params[key] = data_manager.get_context(key, source)
        if "sources" in action:
            params["sources"] = {}
            for source_name in action["sources"]:
                source = self.callback_manager.get(source_name)
                params["sources"][source_name] = source.output_paths()
        self._drawing_params[name] = params

    def _render(self, name, action):
        """
            将历史数据或待绘制样本交给指定回调，绘制后释放样本
        """
        params = self._drawing_params[name]
        draw = partial(self.callback_manager.call, name, action["func"])
        if name not in self._captures:
            data = {}
            for key in action["requires"]:
                data[key] = self.store.get(key, "history", {})
            self._submit_drawing(draw, data, params)
            return

        callback = self.callback_manager.get(name)
        records = self.store.get(name, "pending", [])
        for epoch, data in callback.sample_inputs(records, action["requires"]):
            self._submit_drawing(draw, data, params, epoch if self.stage == "train" else None)

        self.store.clear("pending", name)


def _extra_rng(device):
    """额外前向中的随机时间步和噪声不改变训练的 PyTorch 随机数序列。"""
    devices = [] if device.type == "cpu" else [device]
    return torch.random.fork_rng(devices = devices, device_type = device.type)
