import torch

class FeatureHook:
    """
        用于展示某一层的输出，可挂载任意层
    """

    def __init__(self, module):
        self.output = None
        self.handle = module.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        """
            模型执行到当前层时自动调用
            module：当前网络层
            inputs：当前层的输入
            output：当前层的输出
        """
        if torch.is_tensor(output):
            self.output = output.detach().to("cpu", copy = True)

    def remove(self):
        """
            移除钩子
        """
        self.handle.remove()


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


def register_feature_hooks(model, layers = "block", layer_names = None):
    """
        为模型指定层注册钩子
        model：需要观察的模型
        layers：all 采集叶子层，block 采集完整网络块，custom 采集指定层
        layer_names：custom 模式下的层名称列表
    """
    modules = {}

    # 兼容直接通过 layers 传入层名称列表
    if isinstance(layers, (list, tuple)):
        layer_names = layers
        layers = "custom"

    if layers == "all":
        for name, module in model.named_modules():
            if len(list(module.children())) > 0:
                continue
            modules[name] = module

    elif layers == "block":
        _find_blocks(model, modules)
        if not modules:
            raise ValueError("没有找到网络块，请使用 all 或 custom 模式")

    elif layers == "custom":
        if not isinstance(layer_names, (list, tuple)) or not layer_names:
            raise ValueError("custom 模式需要提供非空的 layer_names 列表")
        for name in layer_names:
            modules[name] = model.get_submodule(name)

    else:
        raise ValueError(f"不支持的特征采集模式：{layers}")

    # 所有层名确认有效后再挂载，防止层名错误时留下部分钩子
    hooks = {}
    for name, module in modules.items():
        hooks[name] = FeatureHook(module)

    return hooks


def remove_feature_hooks(hooks):
    """
        移除所有已注册的钩子
    """
    for hook in hooks.values():
        hook.remove()
