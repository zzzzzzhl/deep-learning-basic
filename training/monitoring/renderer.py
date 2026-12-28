from pathlib import Path
from tempfile import TemporaryDirectory

from core import RENDERERS, VISUALIZATION_PROVIDERS
from utils.visualize import (
    plot_bar_chart, plot_image_grid, plot_layout, plot_heatmaps, plot_bounding_boxes, plot_curves,
    plot_feature_maps, plot_attention_maps, plot_grad_cam, restore_image, spatial_map
)


"""
—————————————————————————————————————————— 绘图数据处理 ——————————————————————————————————————————

    @param requires 从当前样本读取的字段，默认只取 prediction
    @param dataset_params 从数据集读取的参数，例如类别名称
"""

VISUALIZATION_PROVIDERS.register("token_to_spatial", requires = ("features",))(spatial_map)


@VISUALIZATION_PROVIDERS.register("probabilities")
def probabilities(prediction):
    """将当前样本的分类得分转换为概率。"""
    return prediction.float().softmax(dim = -1)


@VISUALIZATION_PROVIDERS.register(
    "classification_caption", requires = ("target", "prediction"), dataset_params = ("classes",)
)
def classification_caption(target, prediction, classes):
    """使用同一次前向的结果生成标题。"""
    confidence, label = probabilities(prediction).max(dim = -1)
    truth = int(target)
    predicted = label.item()
    if classes is not None:
        truth = classes[truth]
        predicted = classes[predicted]

    return (
        f"True: {truth}\n"
        f"Predicted: {predicted}\n"
        f"Confidence: {confidence.item():.2%}"
    )


CURVE_GROUPS = {
    "losses": ("train_losses", "val_losses"),
    "train_losses": ("train_losses",),
    "val_losses": ("val_losses",),
    "metrics": ("metrics",),
    "learning_rates": ("learning_rates",)
}


def drawing_inputs(base, item, params):
    """
        构建时确定需要读取的字段，运行时只处理选中的样本
    """
    requires = list(base.get("requires", ()))
    dataset_params = list(base.get("dataset_params", ()))
    if base.get("composite"):
        return requires, dataset_params
    if base.get("history"):
        targets = item.get("targets", base.get("targets", ()))
        for name in targets:
            requires.extend(CURVE_GROUPS.get(name, CURVE_GROUPS["losses"]))
        params["targets"] = targets
        return requires, dataset_params

    names = []
    if "targets" in base:
        params["targets"] = item.get("targets", base["targets"])
        names.extend(params["targets"])
    if params.get("caption") in VISUALIZATION_PROVIDERS:
        names.append(params["caption"])
    if params.get("extra_images"):
        requires.append("inputs")

    for name in names:
        if name in VISUALIZATION_PROVIDERS:
            inputs, context = _provider_inputs(name)
            requires.extend(inputs)
            dataset_params.extend(context)
        else:
            requires.append(name)
    return requires, dataset_params


def _provider_inputs(name):
    metadata = VISUALIZATION_PROVIDERS.get_metadata(name)
    return metadata.get("requires", ("prediction",)), metadata.get("dataset_params", ())


def _value(name, data):
    """直接读取已有数据，也可以按名称调用注册的数据处理函数。"""
    if name not in VISUALIZATION_PROVIDERS:
        return data[name]

    inputs, context = _provider_inputs(name)
    params = {}
    for key in (*inputs, *context):
        params[key] = data[key]
    return VISUALIZATION_PROVIDERS.get(name)(**params)


def _values(names, data):
    values = {}
    for name in names:
        values[name] = _value(name, data)
    return values


"""
—————————————————————————————————————————— 绘图接口 ——————————————————————————————————————————
"""

class Renderer:
    """按注册名称组织绘图数据，使用同一份采集结果绘制不同图表。"""

    @staticmethod
    def draw(name, data, params):
        """绘图后返回子图名称与保存路径的对应关系，空名称表示主图。"""
        draw = RENDERERS.get(name)
        return draw(**data, **params)

    @staticmethod
    def draw_bar_chart(save_dir, index, targets, top_k = None, **data):
        vectors = _values(targets, data)
        path = Path(save_dir) / f"image_{index:06d}.png"
        plot_bar_chart(vectors, path, data.get("classes"), top_k)
        return {"": path}

    @staticmethod
    def draw_image_grid(save_dir, index, targets, columns = 4, value_range = None, **data):
        """
            原样本使用数据集统计值还原，其他图片可以通过 value_range 指定数值范围
        """
        if value_range is not None:
            low, high = value_range
            if high <= low:
                raise ValueError("value_range 的上限必须大于下限")

        images = {}
        for name, value in _values(targets, data).items():
            if name == "sample":
                value = restore_image(value, data.get("normalize"))
            elif value_range is not None:
                value = (value - low) / (high - low)

            if value.ndim not in (2, 3, 4) or (value.ndim >= 3 and value.size(-3) not in (1, 3, 4)):
                raise ValueError(f"{name} 需要单张或成组的图片，实际形状为 {tuple(value.shape)}")
            if value.ndim == 4:
                for number, image in enumerate(value):
                    images[f"{name} {number}"] = image
            else:
                images[name] = value

        path = Path(save_dir) / f"image_{index:06d}.png"
        plot_image_grid(images, path, columns)
        return {"": path}

    @staticmethod
    def draw_heatmap(save_dir, index, targets, columns = 4, cmap = "turbo", **data):
        maps = _values(targets, data)
        path = Path(save_dir) / f"image_{index:06d}.png"
        plot_heatmaps(maps, path, columns, cmap)
        return {"": path}

    @staticmethod
    def draw_bounding_box(save_dir, index, targets, columns = 2, **data):
        image = restore_image(data["sample"], data.get("normalize"))
        groups = _values(targets, data)
        path = Path(save_dir) / f"image_{index:06d}.png"
        plot_bounding_boxes(image, groups, path, data.get("classes"), columns)
        return {"": path}

    @staticmethod
    def draw_feature_map(sample, features, save_dir, index, targets = ("features",),
                         max_channels = None, normalize = None, **data):
        """
            每次将一层的输出交给转换函数，默认直接绘制卷积特征
            多个转换函数分别保存，避免同一层的图片互相覆盖
        """
        image = restore_image(sample, normalize)
        directory = Path(save_dir) / f"image_{index}"
        data.update(sample = sample, normalize = normalize)
        paths = {}
        for name in targets:
            layers = {}
            for layer, output in features.items():
                layers[layer] = _value(name, {**data, "features": output})

            path = directory / name if len(targets) > 1 else directory
            outputs = plot_feature_maps(image, layers, path, max_channels = max_channels)
            for layer, file in outputs.items():
                key = f"{name}.{layer}" if len(targets) > 1 else layer
                paths[key] = file
        return paths

    @staticmethod
    def draw_attention_map(sample, features, save_dir, index, normalize = None):
        return plot_attention_maps(sample, features, Path(save_dir) / f"image_{index}", normalize = normalize)

    @staticmethod
    def draw_grad_cam(sample, features, gradients, save_dir, index, normalize = None,
                      columns = 4, caption = "Input", inputs = None, extra_images = None, **data):
        """
            @param caption 原图标题或生成标题的函数名
            @param extra_images 附加图片的标题与层名的对应关系
        """
        if caption in VISUALIZATION_PROVIDERS:
            caption = _value(caption, {**data, "sample": sample, "normalize": normalize})

        images = {}
        for title, layer in (extra_images or {}).items():
            images[title] = inputs[layer]

        save_path = Path(save_dir) / f"image_{index}"
        return plot_grad_cam(sample, features, gradients, save_path, normalize = normalize,
                             columns = columns, caption = caption, extra_images = images)

    @staticmethod
    def draw_curve(save_dir, train_losses = None, val_losses = None, metrics = None,
                   learning_rates = None, xlabel = "Epoch", targets = ("losses",)):
        """
            losses 绘制损失总览，指定损失名称时每项单独绘制训练和验证曲线
        """
        paths = {}
        training = _series(train_losses or {})
        validation = _series(val_losses or {})
        for name in targets:
            if name in CURVE_GROUPS:
                continue

            curves = {}
            if name in training:
                curves["Training"] = training[name]
            if name in validation:
                curves["Validation"] = validation[name]
            if not curves:
                raise ValueError(f"没有找到损失记录：{name}")

            paths[name] = Path(save_dir) / f"{name}.png"
            plot_curves(curves, paths[name], title = f"Loss · {name}", xlabel = xlabel, ylabel = "Loss")

        train = _group_losses(training) if "losses" in targets or "train_losses" in targets else {}
        val = _group_losses(validation) if "losses" in targets or "val_losses" in targets else {}
        if learning_rates:
            train["Learning rate"] = _series(learning_rates)
        if metrics:
            val["Metrics"] = _series(metrics)

        if train or val:
            paths[""] = Path(save_dir) / "history.png"
            _plot_history(train, val, paths[""], xlabel)
        return paths

    @staticmethod
    def draw_layout(save_dir, items, sources, layout = None):
        """
            @param items 按配置名引用绘图结果，点号后可指定子图，例如 grad_cam.xy_loss
            @param sources 本次运行已生成的图片路径，曲线由所有样本共用
        """
        indices = None
        for outputs in sources.values():
            if None in outputs:
                continue
            if indices is None:
                indices = set(outputs)
            else:
                indices.intersection_update(outputs)

        if indices is None:
            indices = [None]
        for index in sorted(indices):
            paths = []
            for item in items:
                name, _, key = item.partition(".")
                outputs = sources[name]
                files = outputs[None] if None in outputs else outputs[index]
                if not key and key not in files and len(files) == 1:
                    key = next(iter(files))
                if key not in files:
                    raise ValueError(f"找不到绘图结果 {item}，{name} 可选子图为 {list(files)}")
                paths.append(files[key])

            filename = "layout.png" if index is None else f"image_{index}.png"
            plot_layout(paths, Path(save_dir) / filename, layout)


def _series(history):
    """将按轮次保存的数值整理成每项指标一条曲线。"""
    result = {}
    for epoch, values in history.items():
        for name, value in values.items():
            result.setdefault(name, {})[epoch] = value
    return result


def _group_losses(curves):
    if not curves:
        return {}

    groups = {"Total loss": {"loss": curves.pop("loss")}}
    if curves:
        groups["Loss components"] = curves
    return groups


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
