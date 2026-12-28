from functools import partial
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.ticker import MaxNLocator
import math
import torch
from torchvision.utils import save_image, draw_bounding_boxes


"""
—————————————————————————————————————————— 曲线绘制 ——————————————————————————————————————————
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
def plot_curves(curves, save_path, title = "", xlabel = "Epoch", ylabel = "Value", *, xlim = None):
    """
        在同一个坐标系中绘制一条或多条曲线，每条曲线可以有不同的横坐标

        @param curves 曲线名称与数据点的对应关系，例如 {"A": {1: 0.8, 2: 0.5}, "B": {1: 0.6, 3: 0.4}}
        @param xlim 多张图需要统一横坐标时，传入相同的显示范围
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents = True, exist_ok = True)

    figure, axis = plt.subplots(figsize = (5, 5), constrained_layout = True)
    try:
        axis.set_box_aspect(1)
        axis.xaxis.set_major_locator(MaxNLocator(integer = True, nbins = 6))
        if xlim is not None:
            axis.set_xlim(xlim)

        _draw_curves(axis, curves)
        axis.set_title(title, loc = "left")
        axis.set_xlabel(xlabel)
        axis.set_ylabel(ylabel)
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
—————————————————————————————————————————— 组合绘图 ——————————————————————————————————————————
"""

def plot_layout(paths, save_path, layout = None, *, center = True):
    """
        按顺序拼接已有图片，同一行等高显示，保留每张图片的宽高比

        @param layout 每行的图片数量，例如 [1, 3]，省略时自动排列
        @param center 每行默认居中，设为 False 时左对齐
    """
    count = len(paths)
    if not count:
        raise ValueError("组合绘图至少需要一张图片")
    if layout is None:
        columns = math.ceil(math.sqrt(count))
        layout = []
        for start in range(0, count, columns):
            layout.append(min(columns, count - start))
    if any(size <= 0 for size in layout) or sum(layout) != count:
        raise ValueError(f"layout 每行数量必须为正数，总和应为 {count}")

    # 先读取尺寸，拼接时再逐张加载，避免同时保留所有原图
    sizes = []
    for path in paths:
        with Image.open(path) as image:
            sizes.append(image.size)

    gap = 16
    rows = []
    start = 0
    width = 0
    for size in layout:
        row = sizes[start:start + size]
        rows.append(row)
        width = max(width, sum(w for w, h in row) + gap * (size - 1))
        start += size

    width = min(width, 4096)
    positions = []
    top = 0
    for row in rows:
        space = width - gap * (len(row) - 1)
        height = min(max(h for w, h in row), int(space / sum(w / h for w, h in row)))
        widths = [int(height * w / h) for w, h in row]
        left = (space - sum(widths)) // 2 if center else 0
        for w in widths:
            positions.append((left, top, w, height))
            left += w + gap
        top += height + gap

    canvas = Image.new("RGB", (width, top - gap), "white")
    for path, (x, y, w, h) in zip(paths, positions, strict = True):
        with Image.open(path) as image:
            canvas.paste(image.convert("RGB").resize((w, h), Image.Resampling.LANCZOS), (x, y))

    save_path = Path(save_path)
    save_path.parent.mkdir(parents = True, exist_ok = True)
    canvas.save(save_path)


"""
—————————————————————————————————————————— 向量柱状图 ——————————————————————————————————————————
"""

@plt.rc_context(_FONT_STYLE)
def plot_bar_chart(vectors, save_path, labels = None, top_k = None):
    """
        @param vectors 按名称组织的一维向量，保留原始数值
        @param top_k 仅显示最大的 K 项，省略时按原顺序展示全部
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents = True, exist_ok = True)
    count = max(vector.numel() for vector in vectors.values())
    if top_k is not None:
        if top_k < 1:
            raise ValueError("top_k 必须大于 0")
        count = min(count, top_k)

    size = (5.2 * len(vectors), max(3, count * 0.36 + 1))
    figure, axes = plt.subplots(1, len(vectors), figsize = size, squeeze = False, constrained_layout = True)
    try:
        for axis, (name, vector) in zip(axes[0], vectors.items()):
            if vector.ndim != 1:
                raise ValueError(f"{name} 需要一维向量，实际形状为 {tuple(vector.shape)}")

            values = vector.detach().float().cpu()
            indices = range(len(values))
            use_labels = labels is not None and len(labels) == len(values)
            if top_k is not None:
                values, indices = values.topk(min(top_k, len(values)))
            names = []
            for index in indices:
                names.append(labels[int(index)] if use_labels else str(int(index)))

            bars = axis.barh(range(len(values)), values.numpy(), color = "#3779BD", height = 0.68)
            axis.set_yticks(range(len(names)), names)
            axis.invert_yaxis()
            axis.set_title(name, loc = "left", pad = 12)
            axis.bar_label(bars, fmt = "%.4g", padding = 5, color = "#334155")
            axis.axvline(0, color = "#94A3B8", linewidth = 0.8)
            axis.margins(x = 0.3, y = 0.03)
            axis.tick_params(length = 0)
            axis.spines[:].set_visible(False)
        figure.savefig(save_path, dpi = 150, bbox_inches = "tight")
    finally:
        plt.close(figure)


"""
—————————————————————————————————————————— 二维热力图 ——————————————————————————————————————————
"""

def plot_heatmaps(maps, save_path, columns = 4, cmap = "turbo"):
    """同一张图中的矩阵共用颜色刻度。"""
    values = {}
    for name, value in maps.items():
        if value.ndim == 3 and value.size(0) == 1:
            value = value[0]
        if value.ndim != 2:
            raise ValueError(f"{name} 需要二维矩阵，实际形状为 {tuple(value.shape)}")
        values[name] = value.detach().float().cpu().numpy()

    low = min(value.min() for value in values.values())
    high = max(value.max() for value in values.values())
    scale = plt.cm.ScalarMappable(norm = plt.Normalize(low, high), cmap = cmap)
    images = {}
    for name, value in values.items():
        images[name] = partial(_draw_heatmap, heat = value, scale = scale)
    plot_image_grid(images, save_path, columns, colorbar = (scale, "Value"))


"""
—————————————————————————————————————————— 逐层特征图 ——————————————————————————————————————————
"""

def spatial_map(features):
    """
        将单层特征还原为 [C, H, W]，方形图像块序列允许带一个前置 CLS Token
    """
    if features.ndim == 3:
        return features.float()
    if features.ndim == 2:
        count, channels = features.shape
        side = math.isqrt(count)
        prefix = count - side * side
        if side and prefix in (0, 1):
            patches = features[prefix:]
            return patches.T.reshape(channels, side, side).float()
    raise ValueError(f"需要 [C, H, W] 或方形图像块序列 [N, C]，实际形状为 {tuple(features.shape)}")


def plot_feature_maps(image, features, save_path, max_channels = None):
    """
        保存一张输入图和对应的各层特征图，features 按层名称组织
    """
    directory = Path(save_path)
    paths = {"original": directory / "original.png"}
    plot_image_grid(image.unsqueeze(0), paths["original"])
    for index, (name, output) in enumerate(features.items()):
        path = directory / f"layer_{index:02d}_{name}.png"
        if plot_feature_map(output, path, max_channels):
            paths[name] = path
    return paths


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
    return save_path


"""
—————————————————————————————————————————— 注意力热力图 ——————————————————————————————————————————
"""

def plot_attention_maps(image, features, save_path, normalize = None):
    """
        对比输入图片、CLS 对各个图像块的注意力和叠加结果
        features：按层名保存的单张图片注意力权重 [注意力头数, Token 数, Token 数]
        normalize：预处理使用的 mean 和 std，用于还原图片颜色
    """
    image = restore_image(image, normalize)
    paths = {}
    for name, attention in features.items():
        weights = _cls_attention(attention)
        scale = plt.cm.ScalarMappable(norm = plt.Normalize(0, weights.max()), cmap = "hot")
        heatmap = partial(_draw_heatmap, heat = weights, scale = scale)
        images = {
            "Input": image,
            "CLS attention · head average": heatmap,
            "Overlay": partial(heatmap, background = image, alpha = 0.45)
        }
        paths[name] = Path(save_path) / f"{name}.png"
        plot_image_grid(images, paths[name], colorbar = (scale, "Attention weight"))
    return paths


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

    image = restore_image(image, normalize)
    references = {caption: image}
    for title, value in (extra_images or {}).items():
        references[title] = restore_image(value, normalize)

    # 各层独立归一化，热力图始终叠加在原图上
    scale = plt.cm.ScalarMappable(norm = plt.Normalize(0, 1), cmap = "turbo")
    maps = {}
    for layer, targets in gradients.items():
        feature = spatial_map(features[layer])
        for name, gradient in targets.items():
            gradient = spatial_map(gradient)
            heat = grad_cam(feature.unsqueeze(0), gradient.unsqueeze(0))[0]
            heat = heat / heat.max().clamp_min(torch.finfo(heat.dtype).tiny)
            maps.setdefault(name, {})[layer] = partial(
                _draw_heatmap, heat = heat.detach().cpu().numpy(), scale = scale,
                background = image, interpolation = "bilinear", alpha = 0.52
            )

    paths = {}
    for name, layers in maps.items():
        paths[name] = Path(save_path) / f"{name}.png"
        plot_image_grid(
            layers, paths[name], columns,
            title = f"Grad-CAM  ·  {name}", references = references,
            colorbar = (scale, "Relative intensity per layer")
        )
    return paths


def restore_image(image, normalize):
    image = image.detach().cpu().float()
    if normalize is not None:
        mean = image.new_tensor(normalize["mean"])[:, None, None]
        std = image.new_tensor(normalize["std"])[:, None, None]
        image = image * std + mean
    return image.clamp(0, 1)


"""
—————————————————————————————————————————— 检测结果对比 ——————————————————————————————————————————
"""

def plot_bounding_boxes(image, groups, save_path, classes = None, columns = 2):
    """
        @param groups 每组包含 xyxy 坐标、类别和可选得分
        @param classes 类别名称，省略时显示类别编号
    """
    height, width = image.shape[-2:]
    images = []
    for name, group in groups.items():
        boxes = group["boxes"]
        if group.get("normalized", name == "prediction"):
            boxes = boxes * boxes.new_tensor([width, height, width, height])

        labels = []
        scores = group.get("scores")
        for index, label in enumerate(group["labels"]):
            text = classes[int(label)] if classes is not None else str(int(label))
            if scores is not None:
                text = f"{text} {float(scores[index]):.2f}"
            labels.append(text)

        color = group.get("color", "green" if name == "target" else "red")
        images.append(_draw_boxes(image, boxes, labels, color))

    plot_image_grid(torch.stack(images), save_path, columns = columns)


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


def _draw_curves(axis, curves):
    """按横坐标顺序绘制数据点，单条曲线填充阴影，多条曲线显示图例。"""
    colors = ["#3478F6", "#FF8547", "#16A085", "#8854D0", "#E74C3C", "#87651C"]
    if len(curves) > len(colors):
        colors = plt.get_cmap("turbo", len(curves)).colors

    for index, (name, values) in enumerate(curves.items()):
        x = sorted(values)
        y = []
        for point in x:
            y.append(values[point])

        marker = None
        if len(x) <= 25:
            marker = "o"

        # 绘制曲线和阴影
        color = colors[index]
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
