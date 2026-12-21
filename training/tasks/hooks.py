from contextlib import ExitStack, contextmanager
from functools import partial

import torch
from torch.utils._pytree import keystr, tree_flatten_with_path, tree_leaves, tree_map

from core import BaseManager, builder


"""
—————————————————————————————————————————— 通用钩子 ——————————————————————————————————————————
"""

def resolve_layers(model, paths, gradient = False):
    """
        挂载前先查找所有网络层或参数，避免同一层重复触发
    """
    get_layer = model.get_parameter if gradient else model.get_submodule

    if isinstance(paths, str):
        return get_layer(paths)
    if not isinstance(paths, (list, tuple)):
        raise TypeError("层路径应为字符串、列表或元组")
    if not paths:
        raise ValueError("层路径列表不能为空")

    modules = {}
    seen = set()
    for path in paths:
        if not isinstance(path, str) or not path:
            raise ValueError("层路径必须是非空字符串")
        module = get_layer(path)
        if id(module) in seen:
            raise ValueError(f"重复挂载同一层或参数：{path}")
        seen.add(id(module))
        modules[path] = module
    return modules


class Hook:
    """
        将普通函数挂载到模块或张量，暂停时保留注册关系
        forward 监听前向计算，backward 监听模块反向计算，gradient 监听张量梯度
    """

    def __init__(self, func, event = "forward"):
        self.func = func
        self.event = event
        self.enabled = True
        self.handles = {}

    def register(self, module):
        if self.handles:
            raise ValueError("同一个钩子实例不能重复挂载")

        if not isinstance(module, dict):
            module = {None: module}

        try:
            for path, target in module.items():
                self.handles[path] = self._attach(target)
        except Exception:
            self.remove()
            raise

    def enable(self):
        self.enabled = True

    def disable(self):
        self.enabled = False

    def remove(self):
        for handle in self.handles.values():
            handle.remove()
        self.handles.clear()

    def _attach(self, module):
        if self.event == "forward":
            return module.register_forward_hook(self._call)
        if self.event == "backward":
            return module.register_full_backward_hook(self._call)
        if self.event == "gradient":
            return module.register_hook(self._call)
        raise ValueError(f"不支持的钩子事件：{self.event}")

    def _call(self, *args):
        if self.enabled:
            return self.func(*args)


"""
—————————————————————————————————————————— 单层数据采集 ——————————————————————————————————————————
"""

def _tensors(value):
    """
        展开嵌套输出，保留每个张量的路径，单个张量的路径为空
    """
    leaves, _ = tree_flatten_with_path(value)
    for path, tensor in leaves:
        if torch.is_tensor(tensor):
            yield keystr(path), tensor


class LayerHook(Hook):
    """
        每层只挂载一个前向钩子，采集组件按事件共用本次输入、输出和梯度
        data 按采集名称保存数据，positions 是要保留的样本在批次内的位置
    """

    def __init__(self, captures = ({"type": "features"},)):
        super().__init__(self._hook)
        self.captures = builder.build_captures(captures)
        self.active = set(self.captures)
        self.forward_captures = {}
        self.gradient_captures = {}
        for name, capture in self.captures.items():
            if getattr(capture, "event", "forward") == "gradient":
                self.gradient_captures[name] = capture
            else:
                self.forward_captures[name] = capture

        self._data = {}
        self.positions = None
        self.gradient_handles = []
        self.gradient_outputs = {}
        self.direct_gradients = False
        self.module = None

    @property
    def data(self):
        """
            按采集名称和输出路径查看当前层的数据，单个张量沿用原名称
        """
        result = {}
        for path, captures in self._data.items():
            for name, value in captures.items():
                result[name + path] = value
        return result

    def register(self, module):
        if isinstance(module, dict):
            raise ValueError("每个 LayerHook 只负责一层，多层采集请分别注册")
        super().register(module)
        self.module = module

    @property
    def needs_gradients(self):
        return bool(self.active.intersection(self.gradient_captures))

    def enable(self, positions = None, active = None):
        self.active = set(self.captures) if active is None else active
        self.positions = list(positions) if positions is not None else None
        super().enable()

    def disable(self):
        super().disable()
        self.positions = None
        self.clear()

    def clear(self):
        """
            解绑上一次输出张量的梯度钩子，保留网络层上的前向钩子
        """
        for handle in self.gradient_handles:
            handle.remove()
        self.gradient_handles.clear()
        self.gradient_outputs.clear()
        self._data.clear()

    def remove(self):
        self.disable()
        super().remove()
        self.module = None

    def _hook(self, module, inputs, output):
        self.clear()
        for name, capture in self.forward_captures.items():
            if name not in self.active:
                continue
            value = capture(module, inputs, output)
            for path, tensor in _tensors(value):
                self._data.setdefault(path, {})[name] = self._select(tensor)

        if not self.needs_gradients:
            return

        # 训练时监听反向传播，固定样本分析时由管理器统一求导
        for path, tensor in _tensors(output):
            if not tensor.requires_grad:
                continue
            if self.direct_gradients:
                self.gradient_outputs[path] = tensor
            else:
                handle = tensor.register_hook(partial(self.save_gradient, path))
                self.gradient_handles.append(handle)

    def save_gradient(self, path, gradient, target = "loss"):
        for name, capture in self.gradient_captures.items():
            if name not in self.active:
                continue
            value = capture(gradient, target)
            if value is not None:
                data = self._data.setdefault(path, {})
                data.setdefault(name, {})[target] = self._select(value)

    def _select(self, output):
        """
            只拷贝选中的样本，保留通道和空间维度
        """
        output = output.detach()
        if self.positions is None or output.ndim == 0:
            return output.to("cpu", copy = True)
        return output[self.positions].cpu()

    def get_samples(self):
        """
            按批内位置取出同一样本的全部特征和梯度，绘图时保留输出路径
        """
        data = self._data
        positions = self.positions
        if positions is None:
            count = 0
            for value in tree_leaves(data):
                count = max(count, value.size(0) if value.ndim else 1)
            positions = range(count)

        result = {}
        for offset, position in enumerate(positions):
            result[position] = tree_map(lambda value: value[offset] if value.ndim else value, data)
        return result


"""
—————————————————————————————————————————— 钩子管理 ——————————————————————————————————————————
"""

class HookManager(BaseManager):
    """
        stage_hooks 保存各阶段的注册信息，hooks 只保存当前挂载的钩子
    """

    def __init__(self):
        super().__init__()
        self.stage_hooks = {}
        self.stage_requests = {}
        self.sample_configs = {}
        self.targets = []
        self.direct_gradients = False

    @property
    def hooks(self):
        return self.items

    def configure(self, stage, get_model, requests):
        """
            同一层只挂载一次，不同请求保留各自的采样计划和输出名称
        """
        self.clear_stage(stage)
        layers = {}
        plans = {}
        for name, request in requests.items():
            paths = {}
            captures = request["captures"]
            if captures:
                model = get_model(request.get("model"))
                for path, module in select_layers(model, request).items():
                    if module not in layers:
                        key = (request.get("model"), path)
                        layers[module] = (key, {})
                    key, settings = layers[module]
                    paths[path] = key
                    self._merge_captures(settings, captures)
            plans[name] = {**request, "paths": paths}

        for module, (key, settings) in layers.items():
            hook = LayerHook(settings.values())
            hook.disable()
            self.register(key, module, hook, stage = stage)
        self.stage_requests[stage] = plans

    def _merge_captures(self, settings, captures):
        """
            求导目标按当前批次合并，同名采集的其余参数必须一致
        """
        for item in captures:
            config = item.copy()
            name = config.get("name", config["type"])
            config.pop("targets", None)
            if name in settings and settings[name] != config:
                raise ValueError(f"同一层的 {name} 采集参数不同，请用 name 区分")
            settings[name] = config

    @contextmanager
    def capture(self, samples, direct_gradients = False):
        """
            根据当前样本启用采集，分发结果后立即释放计算图和当前批次的钩子
        """
        positions = {}
        active = {}
        targets = {}
        for name, selected in samples.items():
            config = self.sample_configs[name]
            for key in config["paths"].values():
                positions.setdefault(key, set()).update(selected)
                for item in config["captures"]:
                    capture = item.get("name", item["type"])
                    active.setdefault(key, set()).add(capture)
                    if capture in self.get(key).gradient_captures:
                        for target in item.get("targets", ["loss"]):
                            targets[target] = None

        outputs = {}
        gradient_hooks = []
        try:
            for key, indices in positions.items():
                self.enable(key, sorted(indices), active[key])

            # 手动挂载的层也可以参与本次分析
            for key, hook in self.hooks.items():
                if not isinstance(hook, LayerHook) or not hook.enabled or not hook.needs_gradients:
                    continue
                gradient_hooks.append(hook)
                if key not in active:
                    for capture in hook.gradient_captures.values():
                        for target in getattr(capture, "targets", None) or ["loss"]:
                            targets[target] = None
            self.targets = list(targets)
            self.direct_gradients = direct_gradients or any(name != "loss" for name in targets)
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

    def sample_data(self, config, position, outputs):
        """
            按请求取出当前样本的采集结果，多个使用者共享同一份张量
        """
        data = {}
        for path, key in config["paths"].items():
            values = outputs[key][position]
            for item in config["captures"]:
                name = item.get("name", item["type"])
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

    def register(self, name, module, hook, stage = None):
        """
            按阶段保存目标和钩子，手动使用时可以不指定阶段
        """
        if not hasattr(hook, "register"):
            if not callable(hook):
                raise TypeError("请传入钩子函数或支持注册的钩子对象")
            hook = Hook(hook)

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
        self.stage_requests.pop(stage, None)

    @contextmanager
    def session(self, stage = None):
        """
            仅挂载和移除钩子，保留登记信息供下次运行复用
        """
        try:
            self.sample_configs = self.stage_requests.get(stage, {})
            for name, (module, hook) in self.stage_hooks.get(stage, {}).items():
                self._attach(name, module, hook)
            yield
        finally:
            self.clear()

    def enable(self, name, *args, **kwargs):
        self.get(name).enable(*args, **kwargs)

    def disable(self, name):
        self.get(name).disable()

    def remove(self, name):
        if name not in self.hooks:
            return None
        hook = super().remove(name)
        hook.remove()
        return hook

    def clear(self):
        """
            逐个释放钩子，某个钩子清理失败时仍会清理其余钩子
        """
        self.sample_configs = {}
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
        hook.register(module)
        self.hooks[name] = hook


"""
—————————————————————————————————————————— 网络层选择 ——————————————————————————————————————————
"""

def select_layers(model, config):
    """
        layer 指定单层，layers 可按网络块、叶子层或自定义列表选择多层
    """
    if "layer" in config:
        path = config["layer"]
        return {path: model.get_submodule(path)}

    layers = config.get("layers", "block")
    layer_names = config.get("layer_names")
    modules = {}

    if layers == "all":
        for name, module in model.named_modules():
            if next(module.children(), None) is None:
                modules[name] = module

    elif layers == "block":
        _find_blocks(model, modules)
        if not modules:
            raise ValueError("没有找到网络块，请使用 all 或 custom 模式")

    elif layers == "custom":
        modules = resolve_layers(model, layer_names)

    else:
        raise ValueError(f"不支持的特征采集模式：{layers}")

    return modules


def _find_blocks(module, blocks, name = ""):
    """
        按层级查找最外层的网络块，避免重复采集残差块内部的卷积块
        默认识别类名以 Block 结尾的模块，也可以用 is_feature_block 显式指定
    """
    is_block = type(module).__name__.endswith("Block")
    if getattr(module, "is_feature_block", is_block):
        blocks[name] = module
        return

    for child_name, child in module.named_children():
        if name:
            child_name = name + "." + child_name
        _find_blocks(child, blocks, child_name)
