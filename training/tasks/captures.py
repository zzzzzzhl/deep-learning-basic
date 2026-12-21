from core import CAPTURES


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
