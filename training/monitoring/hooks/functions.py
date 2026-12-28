import torch
from torch.utils._pytree import keystr, tree_flatten_with_path

from core import HOOKS


"""
—————————————————————————————————————————— 前向钩子函数 ——————————————————————————————————————————

    按 PyTorch 的钩子签名接收参数，返回 None 时保持原输出
"""

@HOOKS.register("print_shape")
def print_shape(module, inputs, output):
    """打印当前层各个输出张量的形状。"""
    for path, tensor in iter_tensors(output):
        print(f"{type(module).__name__}{path}: {tuple(tensor.shape)}")


"""
—————————————————————————————————————————— 张量遍历 ——————————————————————————————————————————
"""

def iter_tensors(value):
    """
        展开嵌套输出，保留每个张量的路径，单个张量的路径为空
    """
    leaves, _ = tree_flatten_with_path(value)
    for path, tensor in leaves:
        if torch.is_tensor(tensor):
            yield keystr(path), tensor
