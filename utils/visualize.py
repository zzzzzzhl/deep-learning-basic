from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import math
import torch
from torchvision.utils import save_image, draw_bounding_boxes

"""
—————————————————————————————————————————— 可视化相关组件，所有可视化相关都可以在这里找到 ————————————————————————————————————————
"""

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

                _draw_curves(axis, curves)
                axis.set_title(f"{name} · {title}", loc = "left", fontweight = "bold")
                axis.set_xlabel(xlabel)

        figure.savefig(save_path, dpi = 150)
    finally:
        plt.close(figure)

def plot_feature_maps(image, features, save_path):
    """
        保存一张输入图和对应的各层特征图，features 按层名称组织
    """
    directory = Path(save_path)
    directory.mkdir(parents = True, exist_ok = True)
    save_image(image, directory / "original.png")
    for index, (name, output) in enumerate(features.items()):
        plot_feature_map(output, directory / f"layer_{index:02d}_{name}.png")


def plot_feature_map(features, save_path, max_channels = None):
    """
        绘制单张图片的空间特征图，跳过全连接层等输出的向量
        features：从批次中取出的单张特征图，形状为 [C, H, W]
        max_channels：限制展示的通道数量，None表示全部
    """
    if features is None or features.ndim != 3:
        return

    features = features[:max_channels]

    channels = features.size(0)
    features = features.unsqueeze(1)

    columns = math.ceil(math.sqrt(channels))

    save_path = Path(save_path)
    save_path.parent.mkdir(parents = True, exist_ok = True)

    save_image(
        features,
        save_path,
        nrow = columns,
        normalize = True,
        scale_each = True
    )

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

    # 左右拼接
    result = torch.cat([target_image, pred_image], dim = 2)

    # 保存图片
    save_path = Path(save_path)
    save_path.parent.mkdir(parents = True, exist_ok = True)

    save_image(result, save_path)

"""
—————————————————————————————————————————— 内部绘图函数 ————————————————————————————————————————
"""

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


def _draw_curves(axis, curves):
    """
        在一个子图中绘制多条曲线，每条曲线使用自己的实际记录点
    """
    colors = ["#1769aa", "#d45b18", "#008574", "#8654b3", "#c03866", "#87651c"]
    for index, (name, values) in enumerate(curves.items()):
        x = sorted(values)
        y = []
        for epoch in x:
            y.append(values[epoch])

        marker = None
        if len(x) <= 25:
            marker = "o"

        color = colors[index % len(colors)]
        axis.plot(x, y, label = name, color = color, marker = marker, markersize = 4)

    for spine in axis.spines.values():
        spine.set_color("#98a4b3")
    axis.grid(axis = "y", alpha = 0.25)
    if len(curves) > 1:
        axis.legend(fontsize = 9, framealpha = 0.9)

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
