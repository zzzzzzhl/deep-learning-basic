from core import RENDERERS
from utils.visualize import (
    plot_curve_grid, plot_detection, plot_feature_maps, plot_attention_maps, plot_grad_cam
)


"""
—————————————————————————————————————————— 样本绘图 ——————————————————————————————————————————
"""

RENDERERS.register(
    "feature_map", requires = ("image", "features"),
    save_dir = "outputs/features"
)(plot_feature_maps)

RENDERERS.register(
    "attention_map", requires = ("image", "features"),
    context = ("normalize",), save_dir = "outputs/attention"
)(plot_attention_maps)

RENDERERS.register(
    "grad_cam", requires = ("image", "features", "gradients"),
    context = ("normalize",), save_dir = "outputs/grad_cam", targets = ["score"]
)(plot_grad_cam)

RENDERERS.register(
    "detection", requires = ("image", "target", "prediction"),
    context = ("classes",), stage = "eval", save_dir = "outputs/predictions",
    filename = "image_{index:06d}.png"
)(plot_detection)


"""
—————————————————————————————————————————— 历史曲线 ——————————————————————————————————————————
"""

@RENDERERS.register(
    "loss_curve", requires = ("train_losses", "val_losses", "metrics", "learning_rates"),
    per_sample = False, event = "on_train_end", save_dir = "outputs/curves",
    filename = "history.png"
)
def render_loss_curve(train_losses, val_losses, metrics, learning_rates, save_path):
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

    plot_curve_grid(rows, save_path)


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
