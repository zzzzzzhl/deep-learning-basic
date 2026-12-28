from contextlib import ExitStack, contextmanager

import torch

from core import BaseManager, HOOKS, HOOK_TARGETS, builder
from .captures import get_capture_fields
from .hooks import Hook, LayerHook, resolve_layers, select_layers
from .targets import resolve_target


"""
—————————————————————————————————————————— 钩子管理 ——————————————————————————————————————————
"""

class HookManager(BaseManager):
    """
        管理网络层钩子和采集内容
        阶段结束后保留注册信息，释放挂载句柄
    """

    config_key = "hooks"

    def __init__(self):
        super().__init__()
        self.config = {}
        self.groups = {}
        self.functions = {}
        self.inactive = set()
        self.stage_hooks = {}
        self.prepared_hooks = {}
        self.stage_requests = {}
        self.requests = {}
        self.targets = []
        self.direct_gradients = False

    @classmethod
    def build(cls, config, manager = None):
        """
            保存按阶段整理的网络层和钩子函数
        """
        if manager is None:
            manager = cls()
        manager.config = config or {}
        return manager

    @property
    def hooks(self):
        return self.items

    def prepare(self, stage, get_model):
        """
            解析当前阶段的实际挂载对象，同一层的采集请求共用一份数据
        """
        hooks = {}
        layers = {}
        requests = {}
        for group in self.config.get(stage, ()):
            config = group["target"]
            model = get_model(config.get("model"))
            event = group["event"]
            if event == "gradient":
                paths = config.get("layer", config.get("layer_names"))
                if isinstance(paths, str):
                    paths = [paths]
                target = resolve_layers(model, paths, gradient = True)
            else:
                target = select_layers(model, config)

            for name, func in group["func"].items():
                fields = get_capture_fields(func)
                if fields is None:
                    callback = func if callable(func) else builder.build(func, HOOKS)
                    hooks[name] = (target, Hook(callback, event))
                    continue

                # 一个实际层只创建一次采集函数，保留每个请求各自需要的字段
                paths = {}
                for path, module in target.items():
                    if module not in layers:
                        layers[module] = ((config.get("model"), path), {})
                    key, settings = layers[module]
                    paths[path] = key
                    self._merge_captures(settings, fields)
                requests[name] = {"paths": paths, "fields": fields}

        # 先执行用户函数，再采集该层最终输出
        for module, (key, settings) in layers.items():
            hook = builder.build("capture", HOOKS, fields = settings)
            hook.disable()
            hooks[key] = (module, hook)

        self.prepared_hooks[stage] = hooks
        self.stage_requests[stage] = requests

    def capture_fields(self, stage, name):
        """返回指定监控项由网络层提供的字段。"""
        request = self.stage_requests[stage].get(name, {})
        return request.get("fields", {})

    def _merge_captures(self, settings, captures):
        """
            求导目标按当前批次合并，同名采集的其余参数必须一致
        """
        for name, params in captures.items():
            _, config = builder.split_param(params, "targets")
            if name in settings and settings[name] != config:
                raise ValueError(f"同一层的 {name} 采集参数不同，请用 name 区分")
            settings[name] = config

    @contextmanager
    def activate(self, functions):
        """
            临时启用指定的 (层路径, 函数名)，退出时恢复上一次选择
            手动禁用的函数仍保持禁用
        """
        previous = self.inactive
        self.inactive = set()
        for key, binding in self.functions.items():
            if key not in functions:
                self.inactive.add(binding)
        try:
            yield
        finally:
            self.inactive = previous

    @contextmanager
    def capture(self, samples, direct_gradients = False):
        """
            根据当前样本启用采集，分发结果后立即释放计算图和当前批次的钩子
        """
        positions = {}
        active = {}
        targets = {}
        for name, selected in samples.items():
            if name not in self.requests:
                continue
            config = self.requests[name]
            for key in config["paths"].values():
                positions.setdefault(key, set()).update(selected)
                for capture, item in config["fields"].items():
                    active.setdefault(key, set()).add(capture)
                    if capture in self.get(key).gradient_captures:
                        for target in item.get("targets", ["loss"]):
                            targets[target] = None

        outputs = {}
        gradient_hooks = []
        try:
            # 同一层可复用于不同场景，只有本次选中的采集项参与计算
            for key, indices in positions.items():
                hook = self.get(key)
                hook.enable(sorted(indices), active[key])

            # 手动挂载的层也可以参与本次分析
            for key, hook in self.hooks.items():
                if not isinstance(hook, LayerHook):
                    continue
                if not hook.enabled or not hook.needs_gradients:
                    continue
                gradient_hooks.append(hook)
                if key not in active:
                    for capture in hook.gradient_captures.values():
                        for target in getattr(capture, "targets", None) or ["loss"]:
                            targets[target] = None
            self.targets = list(targets)
            # 只有原始训练损失能直接复用训练的反向传播
            self.direct_gradients = direct_gradients or "loss" in HOOK_TARGETS or any(
                name != "loss" for name in targets
            )
            for hook in gradient_hooks:
                hook.direct_gradients = self.direct_gradients

            yield outputs

            for key in positions:
                outputs[key] = self.get(key).get_samples()
        finally:
            for hook in gradient_hooks:
                hook.direct_gradients = False
                hook.gradient_outputs.clear()
            for key in positions:
                self.disable(key)
            self.targets = []
            self.direct_gradients = False

    def sample_data(self, request_name, position, outputs):
        """
            按请求取出当前样本的采集结果，多个使用者共享同一份张量
        """
        data = {}
        if request_name not in self.requests:
            return data

        config = self.requests[request_name]
        for path, key in config["paths"].items():
            values = outputs[key][position]
            for name, item in config["fields"].items():
                for suffix, captures in values.items():
                    if name not in captures:
                        continue
                    value = captures[name]
                    if name in self.get(key).gradient_captures:
                        value = {target: value[target] for target in item.get("targets", ["loss"]) if target in value}
                        if not value:
                            continue
                    data.setdefault(name, {})[path + suffix] = value
        return data

    def compute_targets(self, task, predictions, batch, losses = None):
        """只计算当前钩子需要的目标，多个损失分项共用一次计算结果。"""
        targets = {}
        if losses is not None:
            losses = task.loss_dict(losses)

        for name in self.targets:
            func = resolve_target(name, task)
            if func is not None:
                targets[name] = func(predictions, batch)
                continue

            if losses is None:
                losses = task.batch_losses(predictions, batch)
            targets[name] = losses[name]

        return targets

    def collect_gradients(self, targets, retain_graph = False):
        """
            每个目标统一求导一次，训练批次保留计算图供主损失反向传播
        """
        outputs = []
        sources = []
        for hook in self.hooks.values():
            if not isinstance(hook, LayerHook) or not hook.direct_gradients:
                continue
            for path, output in hook.gradient_outputs.items():
                outputs.append(output)
                sources.append((hook, path))
        if not outputs:
            raise ValueError("当前批次没有可求导的层输出，请检查钩子挂载位置")

        for index, (name, value) in enumerate(targets.items()):
            gradients = torch.autograd.grad(
                value, outputs,
                retain_graph = retain_graph or index + 1 < len(targets),
                allow_unused = True
            )
            for (hook, path), gradient in zip(sources, gradients, strict = True):
                if gradient is not None:
                    hook.save_gradient(path, gradient, name)

    def register(self, name, module, hook, stage = None, layer = None):
        """
            按阶段保存目标和钩子，手动使用时可以不指定阶段
        """
        if not hasattr(hook, "register"):
            if not callable(hook):
                raise TypeError("请传入钩子函数或支持注册的钩子对象")
            hook = Hook(hook)

        if layer is not None:
            gradient = isinstance(hook, Hook) and hook.event == "gradient"
            module = resolve_layers(module, layer, gradient)
            # 单层函数和多层函数都按路径启停
            if isinstance(layer, str) and isinstance(hook, Hook) and not isinstance(hook, LayerHook):
                module = {layer: module}

        if stage is None:
            self._attach(name, module, hook)
        else:
            hooks = self.stage_hooks.setdefault(stage, {})
            if name in hooks:
                raise KeyError(f"{stage} 阶段的 {name} 已经注册")
            hooks[name] = (module, hook)
        return hook

    def clear_stage(self, stage):
        self.stage_hooks.pop(stage, None)
        self.prepared_hooks.pop(stage, None)
        self.stage_requests.pop(stage, None)

    @contextmanager
    def session(self, stage = None):
        """
            挂载当前阶段的钩子，退出时统一移除
        """
        try:
            self.requests = self.stage_requests.get(stage, {})
            for groups in (self.stage_hooks, self.prepared_hooks):
                for name, (module, hook) in groups.get(stage, {}).items():
                    self._attach(name, module, hook)
            yield
        finally:
            self.clear()

    def enable(self, name, function = None):
        """传名称启用整个钩子，传层路径和函数名只启用该层的函数。"""
        if function is None:
            self.get(name).enable()
        else:
            group, hook = self.functions[name, function]
            group.disabled.discard(hook)

    def disable(self, name, function = None):
        """传名称暂停整个钩子，传层路径和函数名只暂停该层的函数。"""
        if function is None:
            self.get(name).disable()
        else:
            group, hook = self.functions[name, function]
            group.disabled.add(hook)

    def remove(self, name):
        if name not in self.hooks:
            return None
        hook = super().remove(name)
        if isinstance(hook, Hook):
            for path in hook.handles:
                self.functions.pop((path, name), None)
        hook.remove()
        return hook

    def clear(self):
        """
            逐个释放钩子，某个钩子清理失败时仍会清理其余钩子
        """
        self.requests = {}
        with ExitStack() as stack:
            for name in self.hooks:
                stack.callback(self.remove, name)

    def _attach(self, name, module, hook):
        if name in self.hooks:
            raise KeyError(f"{name} 已经挂载")
        if isinstance(hook, LayerHook):
            for key, current in self.hooks.items():
                if isinstance(current, LayerHook) and current.module is module:
                    raise ValueError(f"当前层已由 {key} 采集，请共用该层的数据")

        # 先交给当前会话管理，退出时统一移除已挂载的层。
        self.hooks[name] = hook
        if isinstance(hook, Hook):
            hook.register(module, self)
            if not isinstance(hook, LayerHook):
                for path, group in hook.handles.items():
                    self.functions[path, name] = (group, hook)
        else:
            hook.register(module)
