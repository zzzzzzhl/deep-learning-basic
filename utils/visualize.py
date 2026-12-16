from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import math
from torchvision.utils import save_image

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
    if not rows:
        return

    save_path = Path(save_path)
    save_path.parent.mkdir(parents = True, exist_ok = True)

    # 所有行共用同一套列，缺少的子图留空
    columns = {}
    for groups in rows.values():
        for title in groups:
            if title not in columns:
                columns[title] = len(columns)

    if not columns:
        return

    size = (5 * len(columns), 5 * len(rows))
    figure = plt.figure(figsize = size, constrained_layout = True)
    grid = figure.add_gridspec(len(rows), len(columns))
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

def plot_feature_map(features, save_path, max_channels = None):
    """
        绘制单张图片的空间特征图，跳过全连接层等输出的向量
        features：从批次中取出的单张特征图，形状为 [C, H, W]
        max_channels：限制展示的通道数量，None表示全部
    """
    if features is None or features.ndim != 3:
        return

    if max_channels is not None:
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

"""
—————————————————————————————————————————— 内部绘图函数 ————————————————————————————————————————
"""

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

