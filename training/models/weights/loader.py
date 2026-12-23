import torch
from .mapping import map_layers, match_layers

def load_checkpoint(path, device = "cpu"):
    """
        加载权重
    """
    checkpoint = torch.load(
        path,
        map_location = device,
        weights_only = True
    )

    return checkpoint


def load_weights(model, path, strict = True, key = None, prefix = None,
                 layers = None, match_mode = None):
    """
        加载模型预训练权重

        @param model 需要加载权重的模型或模块
        @param path 权重文件路径
        @param strict 是否严格匹配参数
        @param key 权重所在的字典键名
        @param prefix 需要提取并移除的参数名前缀
        @param layers 手动配置源层到目标层的映射关系
        @param match_mode 指定自动匹配方式，order 按顺序，shape 按形状
    """
    if match_mode is not None and layers is not None:
        raise ValueError("自动匹配和手动映射不能同时启用")

    state_dict = load_checkpoint(path)

    if key is not None:
        state_dict = state_dict[key]

    if prefix is not None:
        state_dict = _extract_weights(state_dict, prefix)

    if match_mode is not None:
        layers = match_layers(model, state_dict, match_mode)

    if layers is not None:
        state_dict = map_layers(state_dict, layers)

    return model.load_state_dict(state_dict, strict = strict)


def _extract_weights(state_dict, prefix):
    """
        提取指定前缀的权重，并移除参数名中的前缀
    """
    weights = {}

    for name, value in state_dict.items():
        if name.startswith(prefix):
            new_name = name[len(prefix):]
            weights[new_name] = value

    if not weights:
        raise ValueError(f"没有找到前缀为 {prefix} 的权重")

    return weights
