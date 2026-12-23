from functools import partial

import torch
from torch.utils._pytree import keystr, tree_flatten_with_path, tree_leaves, tree_map

from core import HOOKS
from .captures import DEFAULT_FIELDS, build_captures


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
    if not paths:
        raise ValueError("层路径列表不能为空")

    modules = {}
    seen = set()
    for path in paths:
        if not path:
            raise ValueError("层路径不能为空")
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

    def register(self, module, manager = None):
        if self.handles:
            raise ValueError("同一个钩子实例不能重复挂载")

        groups = manager.groups if manager is not None else {}
        if not isinstance(module, dict):
            module = {None: module}

        try:
            for path, target in module.items():
                key = (target, self.event)
                if key not in groups:
                    groups[key] = HookGroup(target, self.event, manager)
                group = groups[key]
                group.hooks.append(self)
                self.handles[path] = group
        except Exception:
            self.remove()
            raise

    def enable(self):
        self.enabled = True

    def disable(self):
        self.enabled = False

    def remove(self):
        for group in self.handles.values():
            group.remove(self)
        self.handles.clear()

    def _call(self, *args):
        if self.enabled:
            return self.func(*args)


class HookGroup:
    """
        一个目标的同一种事件只向 PyTorch 注册一次，各函数可独立启停和移除
    """

    def __init__(self, target, event, manager):
        self.manager = manager
        self.key = (target, event)
        self.hooks = []
        self.disabled = set()

        if event == "forward":
            self.handle = target.register_forward_hook(self._forward)
        elif event == "backward":
            self.handle = target.register_full_backward_hook(self._backward)
        elif event == "gradient":
            self.handle = target.register_hook(self._gradient)
        else:
            raise ValueError(f"不支持的钩子事件：{event}")

    def remove(self, hook):
        self.disabled.discard(hook)
        self.hooks.remove(hook)
        if not self.hooks:
            self.handle.remove()
            if self.manager is not None:
                self.manager.groups.pop(self.key)

    def _forward(self, module, inputs, output):
        return self._call(2, module, inputs, output)

    def _backward(self, module, grad_input, grad_output):
        return self._call(1, module, grad_input, grad_output)

    def _gradient(self, gradient):
        return self._call(0, gradient)

    def _call(self, index, *args):
        """
            用户函数返回新值时传给下一个函数，全部返回 None 时保持原结果
        """
        args = list(args)
        result = None
        for hook in tuple(self.hooks):
            if hook in self.disabled:
                continue
            if self.manager is not None and (self, hook) in self.manager.inactive:
                continue
            value = hook._call(*args)
            if value is not None:
                args[index] = value
                result = value
        return result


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


@HOOKS.register("capture")
class LayerHook(Hook):
    """
        每层只挂载一个前向钩子，采集组件按事件共用本次输入、输出和梯度
        data 按采集名称保存数据，positions 是要保留的样本在批次内的位置
    """

    def __init__(self, fields = None):
        super().__init__(self.__call__)
        self.captures = build_captures(DEFAULT_FIELDS if fields is None else fields)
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

    def register(self, module, manager = None):
        if isinstance(module, dict):
            raise ValueError("每个 LayerHook 只负责一层，多层采集请分别注册")
        super().register(module, manager)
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

    def __call__(self, module, inputs, output):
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
—————————————————————————————————————————— 网络层选择 ——————————————————————————————————————————
"""

def select_layers(model, config):
    """
        layer 指定单层，layers 可按网络块、叶子层或自定义列表选择多层
    """
    if "layer" in config:
        path = config["layer"]
        if isinstance(path, str):
            return {path: model.get_submodule(path)}
        return resolve_layers(model, path)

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
