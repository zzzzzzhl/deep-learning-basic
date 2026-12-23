from core import CAPTURES, builder


"""
—————————————————————————————————————————— 前向采集 ——————————————————————————————————————————
"""

@CAPTURES.register("features")
def capture_features(module, inputs, output):
    """
        采集当前层的输出，样本选择和张量拷贝由 LayerHook 统一处理
    """
    return output


@CAPTURES.register("inputs")
def capture_inputs(module, inputs, output, index = 0):
    """
        按参数位置选取当前层的输入，默认取第一个输入
    """
    return inputs[index]


"""
—————————————————————————————————————————— 梯度采集 ——————————————————————————————————————————
"""

@CAPTURES.register("gradients")
class GradientCapture:
    """
        按求导目标筛选输出梯度，省略 targets 时保留所有目标
    """
    event = "gradient"

    def __init__(self, targets = None):
        self.targets = targets

    def __call__(self, gradient, target):
        if self.targets is None or target in self.targets:
            return gradient


"""
—————————————————————————————————————————— 采集组件构建 ——————————————————————————————————————————
"""

DEFAULT_FIELDS = {"features": {}}


def get_capture_fields(func):
    """
        capture 默认采集输出，其他钩子函数不需要采集字段
    """
    if func == "capture":
        return DEFAULT_FIELDS
    if isinstance(func, dict) and func["type"] == "capture":
        return func.get("fields", DEFAULT_FIELDS)


def build_captures(fields):
    """
        字段名对应注册名称，只有使用别名时才需要额外指定 type
    """
    captures = {}
    for name, params in fields.items():
        config = {"type": name, **params}
        captures[name] = builder.build(config, CAPTURES)
    return captures
