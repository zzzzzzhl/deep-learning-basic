from contextlib import ExitStack, contextmanager
from functools import partial
from inspect import signature
from pathlib import Path

import torch
from core import BaseManager
from utils.visualize import plot_feature_maps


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
—————————————————————————————————————————— 钩子管理 ——————————————————————————————————————————
"""

class HookManager(BaseManager):
    """
        stage_hooks 保存各阶段的注册信息，hooks 只保存当前挂载的钩子
    """

    def __init__(self):
        super().__init__()
        self.stage_hooks = {}

    @property
    def hooks(self):
        return self.items

    def sample_hooks(self):
        """
            只遍历需要选取样本的钩子，普通钩子由模型自动触发
        """
        for name, hook in self.hooks.items():
            if hasattr(hook, "sample_config"):
                yield name, hook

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

    @contextmanager
    def session(self, stage = None):
        """
            仅挂载和移除钩子，保留登记信息供下次运行复用
        """
        try:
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
        with ExitStack() as stack:
            for name in self.hooks:
                stack.callback(self.remove, name)

    def _attach(self, name, module, hook):
        if name in self.hooks:
            raise KeyError(f"{name} 已经挂载")
        hook.register(module)
        self.hooks[name] = hook


"""
—————————————————————————————————————————— 单层特征采集 ——————————————————————————————————————————
"""

class FeatureHook(Hook):
    """
        采集网络层的张量输出，指定批内位置时只选择样本，保留其余维度
    """

    def __init__(self, module = None, positions = None, *, enabled = True):
        super().__init__(self._hook)
        self.output = None
        self.enabled = enabled
        self.positions = positions
        self.layer_names = {}
        if module is not None:
            self.register(module)

    def register(self, module):
        super().register(module)
        if isinstance(module, dict):
            for name, layer in module.items():
                self.layer_names[id(layer)] = name

    def enable(self, positions = None):
        """
            指定本次前向计算要采集的批内位置
        """
        self.positions = positions
        super().enable()

    def disable(self):
        """
            暂停采集并释放本次输出，保留钩子
        """
        super().disable()
        self.positions = None
        self.output = None

    def remove(self):
        """
            移除钩子
        """
        self.disable()
        self.layer_names.clear()
        super().remove()

    def _hook(self, module, inputs, output):
        """
            模型执行到当前层时自动调用
            module：当前网络层
            inputs：当前层的输入
            output：当前层的输出
        """
        if not torch.is_tensor(output):
            return
        output = output.detach()
        if self.positions is not None and output.ndim > 0:
            output = output[list(self.positions)]
        output = output.to("cpu", copy = True)
        if self.layer_names:
            if self.output is None:
                self.output = {}
            self.output[self.layer_names[id(module)]] = output
        else:
            self.output = output


"""
—————————————————————————————————————————— 多层特征采集与绘制 ——————————————————————————————————————————
"""

class FeatureHookGroup:
    """
        一个特征图配置对应一组网络层，按采集顺序读取每个样本的特征
    """

    def __init__(self, layers, layer_names):
        self.layers = layers
        self.layer_names = layer_names
        self.hooks = {}

    def register(self, model):
        if self.hooks:
            raise ValueError("同一组特征钩子不能重复挂载")

        self.hooks = register_feature_hooks(
            model, self.layers, self.layer_names, enabled = False
        )

    def enable(self, positions = None):
        if positions is not None:
            positions = list(positions)
        for hook in self.hooks.values():
            hook.enable(positions)

    def disable(self):
        for hook in self.hooks.values():
            hook.disable()

    def get_features(self, offset):
        features = {}
        for layer, hook in self.hooks.items():
            output = hook.output
            if output is not None:
                # 标量属于整个批次，没有可索引的样本维度
                features[layer] = output[offset] if output.ndim else output
        return features

    def remove(self):
        remove_feature_hooks(self.hooks)
        self.hooks.clear()


class FeatureMapHook(FeatureHookGroup):
    """
        利用前向钩子采集选中样本的特征，按配置调用绘图函数
    """

    def __init__(self, config, renderer = plot_feature_maps):
        super().__init__(config["layers"], config["layer_names"])
        max_channels = config.get("max_channels")
        if max_channels is not None:
            if type(max_channels) is not int or max_channels <= 0:
                raise ValueError("max_channels 必须为正整数或 null")
            if "max_channels" in signature(renderer).parameters:
                renderer = partial(renderer, max_channels = max_channels)
        self.sample_config = config
        self.model_name = config.get("model")
        self.renderer = renderer
        self.pending = []

    @contextmanager
    def capture(self, samples, epoch):
        """
            每层只保留选中的批内位置，前向结束后释放本次采集的输出
        """
        try:
            self.enable(samples.keys())
            yield
            for offset, sample in enumerate(samples.values()):
                index, image, _ = sample
                path = Path(self.sample_config["save_dir"]) / f"image_{index}"
                if self.sample_config["stage"] == "train":
                    path = path / f"epoch_{epoch}"
                self.pending.append((image, self.get_features(offset), path))
        finally:
            self.disable()

    def flush(self, event):
        if self.sample_config["event"] != event:
            return

        for image, features, path in self.pending:
            self.renderer(image, features, save_path = path)
        self.pending.clear()

    def remove(self):
        self.pending.clear()
        super().remove()


"""
—————————————————————————————————————————— 特征钩子的挂载与移除 ——————————————————————————————————————————
"""

def register_feature_hooks(model, layers = "block", layer_names = None,
                           positions = None, *, enabled = True):
    """
        为模型指定层注册钩子
        model：需要观察的模型
        layers：all 采集叶子层，block 采集完整网络块，custom 采集指定层
        layer_names：custom 模式下的层名称列表
    """
    modules = {}

    if isinstance(model, dict):
        modules = model
    elif layers == "all":
        for name, module in model.named_modules():
            if next(module.children(), None) is None:
                modules[name] = module

    elif layers == "block":
        _find_blocks(model, modules)
        if not modules:
            raise ValueError("没有找到网络块，请使用 all 或 custom 模式")

    elif layers == "custom":
        if not isinstance(layer_names, (list, tuple)):
            raise ValueError("custom 模式需要提供非空的 layer_names 列表")
        modules = resolve_layers(model, layer_names)

    else:
        raise ValueError(f"不支持的特征采集模式：{layers}")

    # 所有层名确认有效后再挂载，防止层名错误时留下部分钩子
    hooks = {}
    try:
        for name, module in modules.items():
            hooks[name] = FeatureHook(module, positions, enabled = enabled)
    except Exception:
        remove_feature_hooks(hooks)
        raise

    return hooks


def remove_feature_hooks(hooks):
    """
        移除所有已注册的钩子
    """
    for hook in hooks.values():
        hook.remove()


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
