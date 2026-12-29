from functools import partial
from pathlib import Path
from textwrap import wrap
from PIL import Image
from matplotlib import cm, colors, patheffects, rc_context, rcParams
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import math
import torch
from torchvision.utils import save_image, draw_bounding_boxes


"""
—————————————————————————————————————————— 曲线绘制 ——————————————————————————————————————————
"""

_FONT_STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Avenir Next", "Inter", "Segoe UI", "Lato", *rcParams["font.sans-serif"]],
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


@rc_context(_CURVE_STYLE)
def plot_curves(curves, save_path, title = "", xlabel = "Epoch", ylabel = "Value", *, xlim = None):
    """
        在同一个坐标系中绘制一条或多条曲线，每条曲线可以有不同的横坐标

        @param curves 曲线名称与数据点的对应关系，例如 {"A": {1: 0.8, 2: 0.5}, "B": {1: 0.6, 3: 0.4}}
        @param xlim 多张图需要统一横坐标时，传入相同的显示范围
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents = True, exist_ok = True)

    figure = _figure((5, 5))
    axis = figure.subplots()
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
        figure.clear()


"""
—————————————————————————————————————————— 矩阵热力图 ——————————————————————————————————————————
"""

@rc_context(_FONT_STYLE)
def plot_matrix(values, save_path, x_edges, y_labels, *, xlabel = "", ylabel = "",
                title = "", colorbar_label = "", cmap = "magma", value_range = None):
    """
        绘制带刻度的矩阵，每行对应一个独立的观测条件

        @param x_edges 每一列的左右边界，比列数多一个值
        @param value_range 固定颜色范围，方便跨轮比较
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents = True, exist_ok = True)
    figure = _figure((10, max(4, len(y_labels) * 0.65 + 1.7)))
    axis = figure.subplots()
    try:
        low, high = value_range or (None, None)
        heat = axis.pcolormesh(
            x_edges, range(len(y_labels) + 1), values,
            cmap = cmap, vmin = low, vmax = high, edgecolors = "white", linewidth = 0.5
        )
        axis.invert_yaxis()
        axis.set_yticks(torch.arange(len(y_labels)) + 0.5, labels = y_labels)
        axis.set_xticks(x_edges, labels = [f"{x:.2f}" for x in x_edges])
        axis.set_xlabel(xlabel, labelpad = 10)
        axis.set_ylabel(ylabel, labelpad = 10)
        axis.set_title(title, loc = "left", fontsize = 16, pad = 16)
        axis.tick_params(length = 0, pad = 6, colors = "#475569")
        axis.spines[:].set_visible(False)
        figure.colorbar(heat, ax = axis, pad = 0.03).set_label(colorbar_label)
        figure.savefig(save_path, dpi = 180)
    finally:
        figure.clear()


"""
—————————————————————————————————————————— 图片网格 ——————————————————————————————————————————
"""

@rc_context(_FONT_STYLE)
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
    figure = _figure(size)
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
        figure.clear()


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

@rc_context(_FONT_STYLE)
def plot_bar_chart(groups, save_path):
    """
        @param groups 每个标题对应一组数值和标签，格式为 {标题: (一维向量, 标签列表)}
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents = True, exist_ok = True)
    count = max(len(values) for values, labels in groups.values())
    size = (5.2 * len(groups), max(3, count * 0.36 + 1))
    figure = _figure(size)
    axes = figure.subplots(1, len(groups), squeeze = False)
    try:
        for axis, (name, (values, labels)) in zip(axes[0], groups.items()):
            bars = axis.barh(range(len(values)), values, color = "#3779BD", height = 0.68)
            axis.set_yticks(range(len(labels)), labels)
            axis.invert_yaxis()
            axis.set_title(name, loc = "left", pad = 12)
            axis.bar_label(bars, fmt = "%.4g", padding = 5, color = "#334155")
            axis.axvline(0, color = "#94A3B8", linewidth = 0.8)
            axis.margins(x = 0.3, y = 0.03)
            axis.tick_params(length = 0)
            axis.spines[:].set_visible(False)
        figure.savefig(save_path, dpi = 150, bbox_inches = "tight")
    finally:
        figure.clear()


"""
—————————————————————————————————————————— 二维热力图 ——————————————————————————————————————————
"""

def plot_heatmaps(maps, save_path, columns = 4, cmap = "turbo", *, title = None,
                  background = None, references = None, interpolation = "nearest", alpha = 1,
                  value_range = None, colorbar_label = "Value"):
    """
        同一张图中的矩阵共用颜色刻度

        @param maps 标题与二维矩阵的对应关系
        @param background 将热力图叠加在同一张底图上，省略时单独显示
        @param references 放在热力图左侧的参考图片
        @param value_range 色条范围，省略时由所有矩阵的最小值和最大值确定
    """
    scale = _heatmap_scale([maps], cmap, value_range)
    images = _heatmap_images(maps, scale, background, interpolation, alpha)
    plot_image_grid(
        images, save_path, columns, title = title, references = references,
        colorbar = (scale, colorbar_label)
    )


@rc_context(_FONT_STYLE)
def plot_heatmap_rows(rows, save_path, *, title = None, cmap = "turbo", backgrounds = None,
                      references = None, interpolation = "nearest", alpha = 1,
                      value_range = None, colorbar_label = "Value", missing_label = "No additional maps"):
    """
        每组热力图占一行，所有行共用色条，相同的列标题只显示一次

        @param rows 按行名组织的热力图，每行按传入顺序排列
        @param references 各行左侧的参考图片，行名与 rows 对应
        @param backgrounds 各行热力图的底图
    """
    scale = _heatmap_scale(rows.values(), cmap, value_range)
    panels = {}
    for label, maps in rows.items():
        background = backgrounds.get(label) if backgrounds else None
        images = _heatmap_images(maps, scale, background, interpolation, alpha)
        cells = list(references[label].items()) if references else []
        cells.extend(images.items())
        panels[label] = cells

    columns = max(len(row) for row in panels.values())
    shared_titles = set()
    for column in range(columns):
        names = {row[column][0] if column < len(row) else None for row in panels.values()}
        if len(names) == 1:
            shared_titles.add(column)

    widths = [0.05, 0.36] + [1] * columns
    figure = _figure((2.12 * columns + 1.8, 2.28 * len(rows) + 0.9))
    grid = figure.add_gridspec(len(rows), len(widths), width_ratios = widths)
    try:
        if title:
            figure.suptitle(title, fontsize = 16, fontweight = "semibold", color = "#192B46")
        _draw_colorbar(figure, grid[:, 0], scale, colorbar_label)

        for row, (label, cells) in enumerate(panels.items()):
            axis = figure.add_subplot(grid[row, 1])
            axis.set_axis_off()
            axis.text(0.5, 0.5, label, ha = "center", va = "center",
                      color = "#192B46", fontsize = 12, fontweight = "semibold")
            for column, (name, image) in enumerate(cells):
                axis = figure.add_subplot(grid[row, column + 2])
                if row > 0 and column in shared_titles:
                    name = ""
                if len(name) > 22:
                    name = "\n".join(wrap(name.replace(".", ". "), 22)).replace(". ", ".")
                _draw_image(axis, name, image)
                axis.title.set_fontsize(9)
            if len(cells) < columns:
                axis = figure.add_subplot(grid[row, len(cells) + 2:])
                axis.set_axis_off()
                axis.text(0.5, 0.5, "\n".join(wrap(missing_label, 22 * (columns - len(cells)))),
                          ha = "center", va = "center", color = "#64748B", fontsize = 10)

        save_path = Path(save_path)
        save_path.parent.mkdir(parents = True, exist_ok = True)
        figure.savefig(save_path, dpi = 150, bbox_inches = "tight")
    finally:
        figure.clear()


"""
—————————————————————————————————————————— 边界框绘制 ——————————————————————————————————————————
"""

def plot_bounding_boxes(image, groups, save_path, columns = 2):
    """
        @param groups 每组包含像素坐标 boxes、显示文本 labels 和边框颜色 color
    """
    images = []
    for group in groups.values():
        images.append(_draw_boxes(image, **group))

    plot_image_grid(torch.stack(images), save_path, columns = columns)


"""
—————————————————————————————————————————— 内部绘图函数 ——————————————————————————————————————————
"""

def _figure(size):
    """后台绘图只使用独立画布，不创建图形界面或共享 pyplot 的当前窗口。"""
    figure = Figure(figsize = size, constrained_layout = True)
    FigureCanvasAgg(figure)
    return figure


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


def _heatmap_scale(rows, cmap, value_range):
    if value_range is None:
        values = [value for row in rows for value in row.values()]
        low = min(value.min().item() for value in values)
        high = max(value.max().item() for value in values)
    else:
        low, high = value_range
    return cm.ScalarMappable(norm = colors.Normalize(low, high), cmap = cmap)


def _heatmap_images(maps, scale, background, interpolation, alpha):
    images = {}
    for name, value in maps.items():
        if value.ndim == 3 and value.size(0) == 1:
            value = value[0]
        if value.ndim != 2:
            raise ValueError(f"{name} 需要二维矩阵，实际形状为 {tuple(value.shape)}")
        images[name] = partial(
            _draw_heatmap, heat = value.detach().float().cpu().numpy(), scale = scale,
            background = background, interpolation = interpolation, alpha = alpha
        )
    return images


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


def _draw_curves(axis, curves):
    """按横坐标顺序绘制数据点，单条曲线填充阴影，多条曲线显示图例。"""
    colors = ["#3478F6", "#FF8547", "#16A085", "#8854D0", "#E74C3C", "#87651C"]
    if len(curves) > len(colors):
        colors = cm.turbo.resampled(len(curves)).colors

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

    if len(curves) > 3:
        axis.legend(loc = "upper center", bbox_to_anchor = (0.5, -0.16),
                    ncol = 3, frameon = False, labelcolor = "#475569")
    elif len(curves) > 1:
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
