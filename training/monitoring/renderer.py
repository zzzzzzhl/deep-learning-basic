from pathlib import Path

from core import RENDERERS
from utils.visualize import (
    plot_curve_grid, plot_detection, plot_feature_maps, plot_attention_maps, plot_grad_cam
)


"""
—————————————————————————————————————————— 绘图接口 ——————————————————————————————————————————
"""

class Renderer:
    """
        使用传入的样本或历史数据直接绘图，可在实验外单独调用
    """

    @staticmethod
    def draw(name, data, params):
        """
            按注册名称调用绘图函数

            @param name 绘图函数的注册名称
            @param data 当前样本或历史记录
            @param params 绘图参数和保存目录
        """
        draw = RENDERERS.get(name)
        return draw(**data, **params)

    @staticmethod
    def draw_feature_map(sample, features, save_dir, index, max_channels = None):
        plot_feature_maps(sample, features, Path(save_dir) / f"image_{index}", max_channels = max_channels)

    @staticmethod
    def draw_attention_map(sample, features, save_dir, index, normalize = None):
        plot_attention_maps(sample, features, Path(save_dir) / f"image_{index}", normalize = normalize)

    @staticmethod
    def draw_grad_cam(sample, features, gradients, save_dir, index, normalize = None,
                      columns = 4, caption = "Input", inputs = None, extra_images = None):
        """
            @param inputs 按层名保存的当前样本的输入张量
            @param extra_images 附加图片的标题与层名的对应关系
        """
        images = {}
        for title, layer in (extra_images or {}).items():
            images[title] = inputs[layer]

        save_path = Path(save_dir) / f"image_{index}"
        plot_grad_cam(sample, features, gradients, save_path, normalize = normalize,
                      columns = columns, caption = caption, extra_images = images)

    @staticmethod
    def draw_classification_grad_cam(sample, features, gradients, target, prediction,
                                     classes, save_dir, index, normalize = None, columns = 4):
        """
            复用当前预测，在原图上方显示真实类别、预测类别和置信度
        """
        confidence, label = prediction.float().softmax(dim = -1).max(dim = -1)
        caption = (
            f"True: {classes[int(target)]}\n"
            f"Predicted: {classes[label.item()]}\n"
            f"Confidence: {confidence.item():.2%}"
        )
        Renderer.draw_grad_cam(sample, features, gradients, save_dir, index,
                               normalize = normalize, columns = columns, caption = caption)

    @staticmethod
    def draw_detection(sample, target, prediction, classes, save_dir, index):
        save_path = Path(save_dir) / f"image_{index:06d}.png"
        plot_detection(sample, target, prediction, classes, save_path)

    @staticmethod
    def draw_curve(train_losses, val_losses, metrics, learning_rates, save_dir, xlabel = "Epoch"):
        """
            第一行展示训练损失和学习率，第二行展示验证损失和指标
        """
        if not train_losses:
            return

        rows = {"Training": _group_losses(train_losses)}
        rows["Training"]["Learning rate"] = _series(learning_rates)
        if val_losses:
            rows["Validation"] = _group_losses(val_losses)
            if metrics:
                rows["Validation"]["Metrics"] = _series(metrics)

        plot_curve_grid(rows, Path(save_dir) / "history.png", xlabel = xlabel)


def _series(history):
    """
        将按轮次保存的数值整理成每项指标一条曲线
    """
    result = {}
    for epoch, values in history.items():
        for name, value in values.items():
            result.setdefault(name, {})[epoch] = value
    return result


def _group_losses(history):
    curves = _series(history)
    groups = {"Total loss": {"loss": curves.pop("loss")}}
    if curves:
        groups["Loss components"] = curves
    return groups
