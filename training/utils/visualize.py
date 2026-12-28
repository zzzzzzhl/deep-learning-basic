from functools import partial
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.ticker import MaxNLocator
import math
import torch
from torchvision.utils import save_image, draw_bounding_boxes


"""
—————————————————————————————————————————— 训练与验证曲线 ——————————————————————————————————————————
"""

_FONT_STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Avenir Next", "Inter", "Segoe UI", "Lato", *plt.rcParams["font.sans-serif"]],
    "axes.titleweight": "semibold",
    "axes.titlecolor": "#192B46",
    "axes.labelcolor": "#475569"
}

_CURVE_STYLE = {
    **_FONT_STYLE,
    "axes.titlesize": 15,
    "axes.titlepad": 14,
    "axes.labelsize": 11,
    "axes.labelweight": "medium",
    "axes.labelpad": 8,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10
}


@plt.rc_context(_CURVE_STYLE)
def plot_curve(x, y, title, save_path, xlabel = "Epoch", ylabel = "Value"):
    """
        绘制曲线并保存图片
        x：横坐标数据
        y：纵坐标数据
        title：图片标题
        save_path：保存路径
        xlabel：横坐标名称
        ylabel：纵坐标名称
    """

    save_path = Path(save_path)
    save_path.parent.mkdir(parents = True, exist_ok = True)

    plt.figure()
    plt.plot(x, y)

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True)

    plt.savefig(save_path)
    plt.close()


@plt.rc_context(_CURVE_STYLE)
def plot_curve_grid(rows, save_path, xlabel = "Epoch"):
    """
        将多组曲线画在等大的方框中，标题相同的子图上下对齐
        rows：按行名、子图标题、曲线名称、横坐标依次组织的字典
        例如 {"Training": {"Total loss": {"loss": {1: 2.5, 2: 1.8}}}}
        save_path：整张图的保存路径
        xlabel：共用的横坐标名称
    """
    columns = _curve_columns(rows)
    if not columns:
        return

    save_path = Path(save_path)
    save_path.parent.mkdir(parents = True, exist_ok = True)
    column_count = max(columns.values()) + 1
    size = (5 * column_count, 5 * len(rows))
    figure = plt.figure(figsize = size, constrained_layout = True)
    grid = figure.add_gridspec(len(rows), column_count)
    first_axis = None

    try:
        for row, (name, groups) in enumerate(rows.items()):
            for title, curves in groups.items():
                column = columns[title]
                axis = figure.add_subplot(grid[row, column], sharex = first_axis)
                axis.set_box_aspect(1)
                if first_axis is None:
                    first_axis = axis
                    axis.xaxis.set_major_locator(MaxNLocator(integer = True, nbins = 6))

                _draw_curves(axis, curves, row * column_count + column)
                axis.set_title(f"{name} · {title}", loc = "left")
                axis.set_xlabel(xlabel)

        figure.savefig(save_path, dpi = 200)
    finally:
        plt.close(figure)


"""
—————————————————————————————————————————— 图片网格 ——————————————————————————————————————————
"""

@plt.rc_context(_FONT_STYLE)
def plot_image_grid(images, save_path, columns = 4, *, title = None, references = None,
                    colorbar = None, padding = 0, normalize = False):
    """
        @param images 标题与图片的对应关系，也可用接收坐标轴的绘图函数替代单张图片
        @param columns 每行图片数量，超出后自动换行
        @param references 左侧的对比图片，按列排列，不占用每行的图片数量
        @param colorbar 最左侧色条的颜色映射和标题

        单张图片为 [C, H, W] 或 [H, W]，显示范围为 [0, 1]
        传入 [N, C, H, W] 张量时直接拼接原尺寸图片，padding 和 normalize 控制间距和逐图归一化
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents = True, exist_ok = True)

    # 无标题的批量图片直接拼接，避免为每个特征通道创建子图
    if torch.is_tensor(images):
        save_image(
            images, save_path, nrow = columns, padding = padding,
            normalize = normalize, scale_each = True
        )
        return

    if not images:
        return

    columns = min(columns, len(images))
    rows = math.ceil(len(images) / columns)
    widths = [1] * columns
    if references:
        reference_rows = min(rows, len(references))
        reference_columns = math.ceil(len(references) / reference_rows)
        widths.insert(0, reference_columns)
    if colorbar:
        widths.insert(0, 0.045)

    offset = len(widths) - columns
    size = (3.2 * sum(widths) + (0.8 if colorbar else 0), 3.7 * rows + (0.7 if title else 0))
    figure = plt.figure(figsize = size, constrained_layout = True)
    grid = figure.add_gridspec(rows, len(widths), width_ratios = widths)

    try:
        if title:
            figure.suptitle(title, fontsize = 17, fontweight = "semibold", color = "#192B46")
        if colorbar:
            _draw_colorbar(figure, grid[:, 0], *colorbar)
        if references:
            reference_grid = grid[:, offset - 1].subgridspec(reference_rows, reference_columns)
            for index, (name, image) in enumerate(references.items()):
                column, row = divmod(index, reference_rows)
                _draw_image(figure.add_subplot(reference_grid[row, column]), name, image)

        for index, (name, image) in enumerate(images.items()):
            row, column = divmod(index, columns)
            _draw_image(figure.add_subplot(grid[row, offset + column]), name, image)

        figure.savefig(save_path, dpi = 150, bbox_inches = "tight")
    finally:
        plt.close(figure)


"""
—————————————————————————————————————————— 逐层特征图 ——————————————————————————————————————————
"""

def plot_feature_maps(image, features, save_path, max_channels = None):
    """
        保存一张输入图和对应的各层特征图，features 按层名称组织
    """
    directory = Path(save_path)
    plot_image_grid(image.unsqueeze(0), directory / "original.png")
    for index, (name, output) in enumerate(features.items()):
        plot_feature_map(output, directory / f"layer_{index:02d}_{name}.png", max_channels)


def plot_feature_map(features, save_path, max_channels = None):
    """
        绘制单张图片的空间特征图，跳过全连接层等输出的向量
        features：从批次中取出的单张特征图，形状为 [C, H, W]
        max_channels：限制展示的通道数量，None表示全部
    """
    if features is None or features.ndim != 3:
        return

    features = features[:max_channels].unsqueeze(1)
    columns = math.ceil(math.sqrt(features.size(0)))
    plot_image_grid(features, save_path, columns, padding = 2, normalize = True)


"""
—————————————————————————————————————————— 注意力热力图 ——————————————————————————————————————————
"""

def plot_attention_maps(image, features, save_path, normalize = None):
    """
        对比输入图片、CLS 对各个图像块的注意力和叠加结果
        features：按层名保存的单张图片注意力权重 [注意力头数, Token 数, Token 数]
        normalize：预处理使用的 mean 和 std，用于还原图片颜色
    """
    image = _original_image(image, normalize)
    for name, attention in features.items():
        weights = _cls_attention(attention)
        scale = plt.cm.ScalarMappable(norm = plt.Normalize(0, weights.max()), cmap = "hot")
        heatmap = partial(_draw_heatmap, heat = weights, scale = scale)
        images = {
            "Input": image,
            "CLS attention · head average": heatmap,
            "Overlay": partial(heatmap, background = image, alpha = 0.45)
        }
        plot_image_grid(images, Path(save_path) / f"{name}.png", colorbar = (scale, "Attention weight"))


"""
—————————————————————————————————————————— Grad-CAM 热力图 ——————————————————————————————————————————
"""

def plot_grad_cam(image, features, gradients, save_path, normalize = None,
                  columns = 4, caption = "Input", extra_images = None):
    """
        每个求导目标保存一张对比图，左侧为原图，右侧按层排列热力图
        columns：每行展示的网络层数
        caption：原图上方的说明
        extra_images：附加图片的标题与图片张量
    """
    from .ops import grad_cam

    image = _original_image(image, normalize)
    references = {caption: image}
    for title, value in (extra_images or {}).items():
        references[title] = _original_image(value, normalize)

    # 各层独立归一化，热力图始终叠加在原图上
    scale = plt.cm.ScalarMappable(norm = plt.Normalize(0, 1), cmap = "turbo")
    maps = {}
    for layer, targets in gradients.items():
        feature = _spatial_map(features[layer])
        for name, gradient in targets.items():
            gradient = _spatial_map(gradient)
            heat = grad_cam(feature.unsqueeze(0), gradient.unsqueeze(0))[0]
            heat = heat / heat.max().clamp_min(torch.finfo(heat.dtype).tiny)
            maps.setdefault(name, {})[layer] = partial(
                _draw_heatmap, heat = heat.detach().cpu().numpy(), scale = scale,
                background = image, interpolation = "bilinear", alpha = 0.52
            )

    for name, layers in maps.items():
        plot_image_grid(
            layers, Path(save_path) / f"{name}.png", columns,
            title = f"Grad-CAM  ·  {name}", references = references,
            colorbar = (scale, "Relative intensity per layer")
        )


def _spatial_map(value):
    if value.ndim == 3:
        return value.float()
    if value.ndim == 2:
        side = math.isqrt(value.size(0))
        if value.size(0) - side ** 2 in (0, 1):
            patches = value[-side ** 2:]
            return patches.T.reshape(-1, side, side).float()
    raise ValueError("Grad-CAM 需要 [C, H, W] 特征或方形图像块序列 [N, C]")


def _original_image(image, normalize):
    image = image.detach().cpu().float()
    if normalize is not None:
        mean = image.new_tensor(normalize["mean"])[:, None, None]
        std = image.new_tensor(normalize["std"])[:, None, None]
        image = image * std + mean
    return image.clamp(0, 1)


"""
—————————————————————————————————————————— 检测结果对比 ——————————————————————————————————————————
"""

def plot_detection(image, target, prediction, classes, save_path):
    """
        绘制真实标签和预测结果的对比图
        image：输入图片 [C, H, W]
        target：真实标签
        prediction：预测结果
        classes：类别名称列表
        save_path：图片保存路径
    """

    height, width = image.shape[-2:]

    # 真实框
    target_boxes = target["boxes"]
    target_labels = []

    for label in target["labels"]:
        target_labels.append(classes[label.item()])

    # 预测框转换为像素坐标
    pred_boxes = prediction["boxes"]
    scale = pred_boxes.new_tensor([width, height, width, height])
    pred_boxes = pred_boxes * scale

    # 预测类别和置信度
    pred_labels = []

    for label, score in zip(prediction["labels"], prediction["scores"]):
        name = classes[label.item()]
        pred_labels.append(f"{name} {score.item():.2f}")

    # 分别绘制真实框和预测框
    target_image = _draw_boxes(
        image, target_boxes, target_labels, color = "green"
    )

    pred_image = _draw_boxes(
        image, pred_boxes, pred_labels, color = "red"
    )

    images = torch.stack([target_image, pred_image])
    plot_image_grid(images, save_path, columns = 2)


"""
—————————————————————————————————————————— 内部绘图函数 ——————————————————————————————————————————
"""

def _draw_image(axis, title, image):
    """
        普通图片直接显示，叠加图由传入的函数绘制
    """
    if callable(image):
        image(axis)
    else:
        _draw_tensor(axis, image)

    axis.set_title(title, fontsize = 11, pad = 10)
    axis.set_axis_off()


def _draw_tensor(axis, image):
    image = image.detach().cpu().float()
    if image.ndim == 3:
        image = image.permute(1, 2, 0)
    return axis.imshow(image.numpy(), cmap = "gray", vmin = 0, vmax = 1)


def _draw_heatmap(axis, *, heat, scale, background = None, alpha = 1, interpolation = "nearest"):
    """
        将热力图对齐到底图的像素范围，单独展示时使用相同的颜色刻度
    """
    extent = None
    if background is not None:
        extent = _draw_tensor(axis, background).get_extent()

    axis.imshow(
        heat, cmap = scale.cmap, norm = scale.norm,
        extent = extent, interpolation = interpolation, alpha = alpha
    )


def _draw_colorbar(figure, cell, scale, label):
    legend = figure.add_subplot(cell)
    bar = figure.colorbar(scale, cax = legend, orientation = "vertical")
    legend.yaxis.tick_left()
    legend.yaxis.set_label_position("left")
    legend.tick_params(colors = "#64748B", length = 0, pad = 5)
    bar.set_label(label, fontsize = 10, labelpad = 6)
    bar.outline.set_visible(False)


def _cls_attention(attention):
    """
        取各个头的第 0 行，去掉 CLS 自身，对同一图像块的权重取平均
    """
    if attention.ndim != 3 or attention.size(1) != attention.size(2):
        raise ValueError("注意力权重应为 [heads, tokens, tokens]，请挂载到 Softmax 层")

    count = attention.size(-1) - 1
    size = math.isqrt(count)
    if size == 0 or size * size != count:
        raise ValueError("去掉 CLS 后，图像块数量应能排列成正方形")

    weights = attention[:, 0, 1:].detach().float().mean(dim = 0)
    return weights.reshape(size, size).cpu().numpy()


def _curve_columns(rows):
    """
        同名子图上下对齐，不在同一行出现的子图可以共用一列
    """
    title_rows = {}
    for name, groups in rows.items():
        for title in groups:
            title_rows.setdefault(title, set()).add(name)

    columns = {}
    occupied = []
    for title, names in title_rows.items():
        column = 0
        while column < len(occupied) and occupied[column] & names:
            column += 1
        if column == len(occupied):
            occupied.append(set())
        occupied[column].update(names)
        columns[title] = column

    return columns


def _draw_curves(axis, curves, offset = 0):
    """
        在一个子图中绘制多条曲线，每条曲线使用自己的实际记录点
        @param offset 当前子图的起始颜色索引
    """
    colors = ["#3478F6", "#FF8547", "#16A085", "#8854D0", "#E74C3C", "#87651C"]
    for index, (name, values) in enumerate(curves.items()):
        x = sorted(values)
        y = []
        for epoch in x:
            y.append(values[epoch])

        marker = None
        if len(x) <= 25:
            marker = "o"

        # 绘制曲线和阴影
        color = colors[(index + offset) % len(colors)]
        line, = axis.plot(
            x, y,
            label = name,
            color = color,
            linewidth = 2.8,
            marker = marker,
            markersize = 6,
            markeredgecolor = "white",
            markeredgewidth = 1.2,
            solid_capstyle = "round"
        )
        line.set_path_effects([
            patheffects.SimpleLineShadow(offset = (1, -2), shadow_color = color, alpha = 0.25),
            patheffects.Normal()
        ])

        # 单条曲线下方填充浅色，保持纵轴范围不变
        if len(curves) == 1:
            bottom, top = axis.get_ylim()
            axis.fill_between(x, y, bottom, color = color, alpha = 0.1)
            axis.set_ylim(bottom, top)

    axis.set_axisbelow(True)
    axis.grid(axis = "y", color = "#E2E8F0", linewidth = 0.8)
    axis.tick_params(colors = "#64748B", length = 0, pad = 8)
    for spine in axis.spines.values():
        spine.set_color("#E2E8F0")

    if len(curves) > 1:
        axis.legend(frameon = False, labelcolor = "#475569")


def _draw_boxes(image, boxes, labels, color = "green"):
    """
        这个用于画目标检测的框
        在图片上绘制边界框
        image：图片 [C, H, W]，取值范围为 0 到 1
        boxes：像素坐标 [N, 4]，格式为 xyxy
        labels：每个框显示的文本
        color：边界框颜色
    """

    image = image.detach().cpu()
    if len(boxes) == 0:
        return image.clamp(0, 1)
    boxes = boxes.detach().cpu()

    image = (image.clamp(0, 1) * 255).byte()

    image = draw_bounding_boxes(
        image,
        boxes,
        labels = labels,
        colors = color,
        width = 2
    )

    return image.float() / 255
