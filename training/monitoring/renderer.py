import math
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import torch
from torch.utils._pytree import tree_map_only

from core import Config, RENDERERS, VISUALIZATION_PROVIDERS
from utils.visualize import (
    plot_bar_chart, plot_bounding_boxes, plot_curves, plot_heatmaps, plot_heatmap_rows,
    plot_image_grid, plot_layout, plot_matrix
)
from . import providers


"""
—————————————————————————————————————————— 单张图片绘制 ——————————————————————————————————————————

    @param provider 省略 provider 时使用的转换头，绘图函数的第一个参数接收转换结果
    @param extras 绘图需要的附加输入，按参数名指定转换头
    @param comparison 指定 params.compare 后，接收同一样本各行的转换结果
    @param trigger 默认触发阶段、事件和间隔
    @param output 默认保存目录
"""

@RENDERERS.register(
    "bar_chart", provider = "bar_values",
    trigger = {"stage": "eval", "event": None, "interval": 1},
    output = {"save_dir": "outputs/bar_chart"}
)
def draw_bar_chart(groups, save_dir, index):
    path = Path(save_dir) / f"image_{index:06d}.png"
    plot_bar_chart(groups, path)
    return {"": path}


@RENDERERS.register(
    "image_grid", provider = "grid_images",
    trigger = {"stage": "eval", "event": None, "interval": 1},
    output = {"save_dir": "outputs/image_grid"}
)
def draw_image_grid(images, save_dir, index = None, columns = 4):
    filename = "samples.png" if index is None else f"image_{index:06d}.png"
    path = Path(save_dir) / filename
    plot_image_grid(images, path, columns)
    return {"": path}


@RENDERERS.register(
    "bounding_box", provider = "bounding_box_groups", extras = {"image": "restore_image"},
    trigger = {"stage": "eval", "event": None, "interval": 1},
    output = {"save_dir": "outputs/predictions"}
)
def draw_bounding_box(groups, image, save_dir, index, columns = 2):
    path = Path(save_dir) / f"image_{index:06d}.png"
    plot_bounding_boxes(image, groups, path, columns)
    return {"": path}


"""
—————————————————————————————————————————— 特征图与热力图 ——————————————————————————————————————————
"""

@RENDERERS.register(
    "feature_map", provider = "feature_maps", extras = {"image": "restore_image"},
    trigger = {"stage": "train", "event": None, "interval": 1},
    output = {"save_dir": "outputs/features"}
)
def draw_feature_map(layers, image, save_dir, index, max_channels = None):
    """每层的通道拼成一张图，按原始层序号保存。"""
    directory = Path(save_dir) / f"image_{index}"
    paths = {"original": directory / "original.png"}
    plot_image_grid(image.unsqueeze(0), paths["original"])
    for number, layer, feature in layers:
        channels = feature[:max_channels].unsqueeze(1)
        columns = math.ceil(math.sqrt(len(channels)))
        paths[layer] = directory / f"layer_{number:02d}_{layer}.png"
        plot_image_grid(channels, paths[layer], columns, padding = 2, normalize = True)
    return paths


def _compare_heatmaps(rows, save_dir, index, label, cmap = "turbo", caption = "Input", title = None):
    """同组数据共用颜色刻度，带底图时在每行左侧显示原图和参考图片。"""
    groups = {}
    references = {}
    backgrounds = {}
    for row, inputs in rows.items():
        for name, layers in _map_groups(inputs["values"]).items():
            groups.setdefault(name, {})[row] = layers
        if "image" in inputs:
            image = inputs["image"]
            backgrounds[row] = image
            references[row] = {inputs.get("caption", caption): image, **inputs.get("extra_images", {})}

    options = {}
    if backgrounds:
        options = {
            "backgrounds": backgrounds, "references": references,
            "interpolation": "bilinear", "alpha": 0.52, "value_range": (0, 1),
            "colorbar_label": "Relative intensity per map"
        }

    heading = title or ("Grad-CAM" if backgrounds else "Heatmap")
    paths = {}
    for name, maps in groups.items():
        title = heading
        path = Path(save_dir) / f"image_{index:06d}.png"
        if name:
            title += f"  ·  {name}"
            path = Path(save_dir) / f"image_{index}" / f"{name}.png"
        plot_heatmap_rows(maps, path, title = f"{title}  ·  {label}", cmap = cmap, **options)
        paths[name] = path
    return paths


@RENDERERS.register(
    "heatmap", provider = "heatmaps", comparison = _compare_heatmaps,
    trigger = {"stage": "eval", "event": None, "interval": 1},
    output = {"save_dir": "outputs/heatmap"}
)
def draw_heatmap(maps, save_dir, index, columns = 4, cmap = "turbo", title = None):
    """二维矩阵共用一张图，按目标分组的矩阵每组保存一张。"""
    paths = {}
    for name, layers in _map_groups(maps).items():
        path = Path(save_dir) / f"image_{index:06d}.png"
        if name:
            path = Path(save_dir) / f"image_{index}" / f"{name}.png"
        plot_heatmaps(layers, path, columns, cmap, title = title)
        paths[name] = path
    return paths


def _grad_cam_extras(params):
    extras = {"image": "restore_image"}
    if params.get("caption") in VISUALIZATION_PROVIDERS:
        extras["caption"] = params["caption"]
    if params.get("extra_images"):
        extras["extra_images"] = "reference_images"
    return extras


@RENDERERS.register(
    "grad_cam", provider = "loss_grad_cam", extras = _grad_cam_extras, comparison = _compare_heatmaps,
    trigger = {"stage": "train", "event": None, "interval": 1},
    output = {"save_dir": "outputs/grad_cam"}
)
def draw_grad_cam(maps, image, save_dir, index, columns = 4, caption = "Input", extra_images = None):
    """左侧显示原图及附加图片，右侧按层叠加热力图。"""
    references = {caption: image, **(extra_images or {})}
    paths = {}
    for name, layers in _map_groups(maps).items():
        title = f"Grad-CAM  ·  {name}" if name else "Heatmap"
        paths[name] = Path(save_dir) / f"image_{index}" / f"{name or 'heatmap'}.png"
        plot_heatmaps(
            layers, paths[name], columns, title = title,
            background = image, references = references, interpolation = "bilinear",
            alpha = 0.52, value_range = (0, 1), colorbar_label = "Relative intensity per layer"
        )
    return paths


def _map_groups(maps):
    """支持单张矩阵、按标题组织的矩阵和按目标分组的多层矩阵。"""
    if not isinstance(maps, dict):
        return {"": {"": maps}}
    if not maps or isinstance(next(iter(maps.values())), dict):
        return maps
    return {"": maps}


"""
—————————————————————————————————————————— 矩阵与多行图片 ——————————————————————————————————————————
"""

@RENDERERS.register(
    "matrix", provider = "frequency_error", history = True,
    trigger = {"stage": "train", "event": "on_epoch_end", "interval": 1},
    output = {"save_dir": "outputs/matrix"}
)
def draw_matrix(matrix, save_dir, cmap = "magma", value_range = None):
    """使用横轴分界点和纵轴标签绘制二维数值。"""
    epoch = matrix.pop("epoch")
    path = Path(save_dir) / f"epoch_{epoch}.png"
    plot_matrix(**matrix, save_path = path, cmap = cmap, value_range = value_range)
    return {"": path}


@RENDERERS.register(
    "image_rows", provider = "denoising_images", history = True,
    trigger = {"stage": "train", "event": "on_epoch_end", "interval": 1},
    output = {"save_dir": "outputs/image_rows"}
)
def draw_image_rows(groups, save_dir):
    """按样本分图，按行对比不同条件下的同一组图片。"""
    epoch, samples = groups
    paths = {}
    for index, rows in samples.items():
        images = {}
        for label, row in rows.items():
            for name, image in row.items():
                images[f"{label}  ·  {name}"] = image

        path = Path(save_dir) / f"epoch_{epoch}" / f"image_{index:06d}.png"
        columns = len(next(iter(rows.values())))
        plot_image_grid(images, path, columns, title = f"Sample {index}  ·  Epoch {epoch}")
        paths[str(index)] = path
    return paths


"""
—————————————————————————————————————————— 曲线与组合图 ——————————————————————————————————————————
"""

@RENDERERS.register(
    "curve", provider = "series", history = True,
    trigger = {"stage": "train", "event": "on_train_end", "interval": 1},
    output = {"save_dir": "outputs/curves"}
)
def draw_curve(groups, save_dir, xlabel = "Epoch"):
    train, val, losses = groups
    paths = {}
    for name, curves in losses.items():
        paths[name] = Path(save_dir) / f"{name}.png"
        plot_curves(curves, paths[name], title = f"Loss · {name}", xlabel = xlabel, ylabel = "Loss")

    if train or val:
        paths[""] = Path(save_dir) / "history.png"
        _plot_history(train, val, paths[""], xlabel)
    return paths


@RENDERERS.register(
    "layout", provider = "layout_paths", composite = True,
    trigger = {"stage": "train", "event": "on_train_end", "interval": 1},
    output = {"save_dir": "outputs/layout"}
)
def draw_layout(groups, save_dir, layout = None):
    """按样本组合已保存的图片，只有历史曲线时保存一张总图。"""
    for index, paths in groups.items():
        filename = "layout.png" if index is None else f"image_{index}.png"
        plot_layout(paths, Path(save_dir) / filename, layout)


def _plot_history(train, val, save_path, xlabel):
    """
        训练和验证共用横坐标，同类损失上下对齐，单图直接保存
    """
    panels = []
    for stage, groups in (("Training", train), ("Validation", val)):
        for title, curves in groups.items():
            panels.append((f"{stage} · {title}", curves))

    if len(panels) == 1:
        title, curves = panels[0]
        plot_curves(curves, save_path, title, xlabel, ylabel = "")
        return

    points = set()
    for title, curves in panels:
        for values in curves.values():
            points.update(values)

    xlim = None
    if len(points) > 1:
        start, end = min(points), max(points)
        margin = (end - start) * 0.05
        xlim = (start - margin, end + margin)

    with TemporaryDirectory() as directory:
        paths = []
        for index, (title, curves) in enumerate(panels):
            path = Path(directory) / f"{index}.png"
            plot_curves(curves, path, title, xlabel, ylabel = "", xlim = xlim)
            paths.append(path)

        layout = [len(groups) for groups in (train, val) if groups]
        plot_layout(paths, save_path, layout, center = False)


"""
—————————————————————————————————————————— 统一绘图流程 ——————————————————————————————————————————
"""

def _bindings(base, provider, params):
    """主转换头提供绘图数据，附加转换头提供原图、标题等独立参数。"""
    extras = base.get("extras", {})
    if callable(extras):
        extras = extras(params)
    return {"values": provider, **extras}


def drawing_config(item):
    """普通绘图使用一个转换头，需要求导时允许每组层分别指定转换头。"""
    base = RENDERERS.get_metadata(item["func"])
    provider = item.get("provider") or base["provider"]
    params = Config.merge_config(base.get("params", {}), item.get("params", {}))
    if "compare" in params and "comparison" not in base:
        raise ValueError(f"{item['func']} 不支持按行对比")

    groups = item.get("hook", {})
    if not isinstance(groups, list):
        groups = [groups]

    if not groups:
        raise ValueError("hook 分组不能为空")
    graph_providers = []
    for group in groups:
        name = group.get("provider", provider)
        if VISUALIZATION_PROVIDERS.get_metadata(name).get("graph"):
            graph_providers.append(name)

    if graph_providers and len(graph_providers) != len(groups):
        raise ValueError("同一绘图项的各组层需要使用同类输入，不能混用同步求导和普通转换头")
    if len(groups) > 1 and not graph_providers:
        raise ValueError("普通转换头选择多层时请使用 hook.layer 列表")

    provider = groups[0].get("provider", provider)
    requires = list(base.get("requires", ()))
    dataset_params = list(base.get("dataset_params", ()))
    for name in _bindings(base, provider, params).values():
        fields, context = providers.provider_inputs(name)
        requires.extend(fields)
        dataset_params.extend(context)

    return {
        **base, "provider": provider, "params": params,
        "graph_providers": graph_providers,
        "requires": tuple(dict.fromkeys(requires)),
        "dataset_params": tuple(dict.fromkeys(dataset_params))
    }


"""
—————————————————————————————————————————— 后台绘图 ——————————————————————————————————————————
"""

# Matplotlib 的字体和样式是进程级配置，并发实验也要串行使用。
_render_lock = Lock()


def _draw_in_background(draw, data, params, epoch):
    with _render_lock, torch.no_grad():
        draw(data, params, epoch)


def _snapshot(tensor):
    return tensor.detach().to("cpu", copy = True)


@contextmanager
def render_queue(max_pending = 4):
    """
        每个阶段共用一个有界队列，按提交顺序先保存子图再拼接。
        队列满时等待最早的任务，退出时等待全部写入并向主线程传递异常。
    """
    pending = deque()
    with ThreadPoolExecutor(max_workers = 1, thread_name_prefix = "render") as worker:
        def submit(draw, data, params, epoch = None):
            while pending and (pending[0].done() or len(pending) >= max_pending):
                pending.popleft().result()

            # 冻结本次样本和历史记录，组合图路径由同一个工作线程依次写入和读取。
            snapshot = tree_map_only(torch.Tensor, _snapshot, data)
            pending.append(worker.submit(_draw_in_background, draw, snapshot, params, epoch))

        yield submit
        for future in pending:
            future.result()


class Renderer:
    """按配置依次获取数据、执行转换、调用绘图函数，返回子图名称与路径的对应关系。"""

    @staticmethod
    def draw(name, data, params, *, provider = None):
        base = RENDERERS.get_metadata(name)
        bindings = _bindings(base, provider or base["provider"], params)
        options = params.copy()
        if "index" in data:
            options["index"] = data["index"]

        def convert(sample):
            inputs = {}
            for key, func in bindings.items():
                inputs[key] = providers.convert(func, sample, params, options)
            return inputs

        if "rows" in data:
            # 每一组占一整行，列数由该组的参考图和热力图数量决定
            options.pop("columns", None)
            rows = {}
            for label, sample in data["rows"].items():
                rows[label] = convert(sample)
            label = f"Sample {data['index']}"
            if "variant" in data:
                label += "  ·  " + data["variant"].replace("_", " ")
            return base["comparison"](rows, label = label, **options)

        inputs = convert(data)
        values = inputs.pop("values")
        options.update(inputs)
        return RENDERERS.get(name)(values, **options)
