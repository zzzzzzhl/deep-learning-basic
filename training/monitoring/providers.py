from functools import cached_property

import torch

from core import VISUALIZATION_PROVIDERS
from utils import ops


"""
—————————————————————————————————————————— 绘图数据转换 ——————————————————————————————————————————

    @param requires 按参数名读取的固定字段
    @param fields 按注册顺序取出多个字段，组成 values 字典
    @param graph 需要原始计算图时，在当前前向结束后同步调用 Provider
    @param dataset_params 从数据集读取的参数，例如 classes 和 normalize
    @param params 从绘图配置读取的可选参数，省略时沿用函数默认值
"""

@VISUALIZATION_PROVIDERS.register(
    "classification_caption", requires = ("target", "prediction"), dataset_params = ("classes",)
)
def classification_caption(target, prediction, classes = None):
    """使用同一次前向的结果生成标题。"""
    confidence, label = _probabilities(prediction).max(dim = -1)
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


"""
—————————————————————————————————————————— 空间特征转换 ——————————————————————————————————————————
"""

@VISUALIZATION_PROVIDERS.register("feature_maps", requires = ("features",))
def feature_maps(features):
    """保留各层的空间特征和原始层序号。"""
    for index, (layer, value) in enumerate(features.items()):
        if value is not None and value.ndim == 3:
            yield index, layer, value


@VISUALIZATION_PROVIDERS.register("token_to_spatial", requires = ("features",), params = ("grid_size",))
def token_to_spatial(features, grid_size = None):
    """将各层的图像块序列还原为空间特征。"""
    for index, (layer, value) in enumerate(features.items()):
        yield index, layer, _spatial_map(value, grid_size)


def _spatial_map(features, grid_size = None):
    """保留 [C, H, W] 特征。对于 [N, C] 序列，比网格多出的首个位置视为 CLS。"""
    if features.ndim == 3:
        return features.float()
    if features.ndim != 2:
        raise ValueError(f"需要 [C, H, W] 或 [N, C] 特征，实际形状为 {tuple(features.shape)}")

    count = features.size(0)
    if grid_size is None:
        grid_size = ops.square_grid_size(count)

    height, width = grid_size
    if count == height * width + 1:
        features = features[1:]
    return ops.to_grid(features.T, grid_size).float()


"""
—————————————————————————————————————————— 注意力权重转换 ——————————————————————————————————————————
"""

@VISUALIZATION_PROVIDERS.register("cls_attention", requires = ("features",), params = ("grid_size",))
def cls_attention(features, grid_size = None):
    """
        对各个头的 CLS 查询取平均，去掉 CLS 自身，保留对图像块的注意力

        @param features 按层名保存的 Softmax 输出，每层为 [heads, tokens, tokens]
        @param grid_size 图像块的行数和列数，正方形网格可省略
    """
    maps = {}
    for layer, attention in features.items():
        weights = ops.mean(attention[:, 0, 1:])
        maps[layer] = ops.to_grid(weights, grid_size)
    return maps


@VISUALIZATION_PROVIDERS.register(
    "spatial_attention", requires = ("features",), params = ("grid_size", "positions")
)
def spatial_attention(features, grid_size = None, positions = ()):
    """
        多头平均后，分别计算所有查询的平均注意力和指定位置的注意力

        @param positions 查询位置列表，每个位置为 [行, 列]，从 0 开始
    """
    queries = {}
    for row, column in positions:
        queries[f"Position ({row}, {column})"] = (row, column)
    return _attention_maps(features, grid_size, queries)


@VISUALIZATION_PROVIDERS.register(
    "guided_attention", requires = ("features", "provided"), params = ("guide_layer", "top_k")
)
def guided_attention(features, provided, guide_layer, top_k = 5):
    """
        用同一样本的空间响应图选择注意力查询位置，每个位置对应注意力矩阵的一行。

        @param provided data.reference 指定的转换结果，按分数名称和层名组织
        @param guide_layer 与注意力查询网格对应的特征层
        @param top_k 最多选取的正响应位置数，没有明显峰值时只显示全局平均图
    """
    if top_k < 1:
        raise ValueError("top_k 必须大于 0")

    groups = {}
    for name, layers in provided.items():
        if guide_layer not in layers:
            continue

        heat = layers[guide_layer]
        height, width = heat.shape
        queries = {}
        if heat.max() > heat.min():
            values = heat.flatten()
            indices = values.argsort(descending = True, stable = True)
            for index in indices[:top_k].tolist():
                if values[index] <= 0:
                    break
                row, column = divmod(index, width)
                rank = len(queries) + 1
                queries[f"Top {rank}  ·  ({row}, {column})"] = (row, column)

        groups[name] = _attention_maps(features, (height, width), queries)

    if not groups:
        raise ValueError(f"参考图中找不到指定的层 {guide_layer}")
    if len(groups) == 1:
        maps, = groups.values()
        return maps
    return groups


def _attention_maps(features, grid_size, queries):
    """先对各个头取平均，再按照特征图展平时的行列顺序选择查询。"""
    maps = {}
    for layer, attention in features.items():
        weights = ops.to_grid(ops.mean(attention), grid_size)
        height, width = weights.shape[-2:]
        prefix = f"{layer} · " if len(features) > 1 else ""
        maps[prefix + "Global"] = ops.mean(weights)

        by_position = ops.to_grid(weights, (height, width), dim = 0)
        for title, (row, column) in queries.items():
            if not (0 <= row < height and 0 <= column < width):
                raise ValueError(f"位置 ({row}, {column}) 超出 {height} × {width} 的注意力网格")
            maps[prefix + title] = by_position[row, column]
    return maps


"""
—————————————————————————————————————————— 热力图 ——————————————————————————————————————————
"""

@VISUALIZATION_PROVIDERS.register("heatmaps", fields = ("prediction",))
def heatmaps(values):
    """按标题组织二维矩阵，多组输出使用字段名区分。"""
    maps = {}
    for name, value in values.items():
        if isinstance(value, dict):
            prefix = f"{name} · " if len(values) > 1 else ""
            for title, matrix in value.items():
                maps[prefix + title] = matrix
        else:
            maps[name] = value
    return maps


"""
—————————————————————————————————————————— 依赖计算图的转换头 ——————————————————————————————————————————
"""

class ForwardData:
    """仅在本次前向结束到反向传播之前使用，多个转换头共用同一份损失。"""

    def __init__(self, task, batch, predictions, losses):
        self.task = task
        self.batch = batch
        self.predictions = predictions
        if losses is not None:
            self.losses = task.loss_dict(losses)

    @cached_property
    def losses(self):
        return self.task.batch_losses(self.predictions, self.batch)


class GradCAMProvider:
    """
        子类决定对什么求导，同一项分数对整组层只求导一次。

        @param outputs 仍处在计算图中的完整批次输出，按层名组织
        @param positions 求导后要保留的样本位置
        @param retain_graph 后续仍有其他转换头或训练反向传播时保留计算图
    """

    @classmethod
    def compute(cls, data, outputs, positions, retain_graph, grid_size = None):
        scores = cls.scores(data)
        if not scores:
            raise ValueError("没有可求导的分数或损失")
        results = {position: {} for position in positions}
        for index, (name, score) in enumerate(scores.items()):
            gradients = torch.autograd.grad(
                score, tuple(outputs.values()),
                retain_graph = retain_graph or index + 1 < len(scores),
                allow_unused = True
            )

            for (layer, output), gradient in zip(outputs.items(), gradients, strict = True):
                if gradient is None:
                    continue
                for position in positions:
                    feature = _spatial_map(output.detach()[position], grid_size)
                    grad = _spatial_map(gradient[position], grid_size)
                    weights = ops.mean(grad, dim = (-2, -1))
                    heat = ops.channel_weighted_sum(feature, weights).relu()
                    maps = results[position].setdefault(name, {})
                    maps[layer] = ops.normalize_by_max(heat).cpu()
            if not any(name in item for item in results.values()):
                raise ValueError(f"{name} 与选中的层没有梯度关联")
        return results


@VISUALIZATION_PROVIDERS.register("loss_grad_cam", graph = True, params = ("grid_size",))
class LossGradCAM(GradCAMProvider):
    """默认对任务总损失求导，子类可指定某一项损失。"""

    loss_name = "loss"

    @classmethod
    def scores(cls, data):
        return {cls.loss_name: data.losses[cls.loss_name]}


@VISUALIZATION_PROVIDERS.register("xy_loss_grad_cam", graph = True, params = ("grid_size",))
class XYLossGradCAM(LossGradCAM):
    loss_name = "xy_loss"


@VISUALIZATION_PROVIDERS.register("wh_loss_grad_cam", graph = True, params = ("grid_size",))
class WHLossGradCAM(LossGradCAM):
    loss_name = "wh_loss"


@VISUALIZATION_PROVIDERS.register("obj_loss_grad_cam", graph = True, params = ("grid_size",))
class ObjectLossGradCAM(LossGradCAM):
    loss_name = "obj_loss"


@VISUALIZATION_PROVIDERS.register("noobj_loss_grad_cam", graph = True, params = ("grid_size",))
class NoObjectLossGradCAM(LossGradCAM):
    loss_name = "noobj_loss"


@VISUALIZATION_PROVIDERS.register("class_loss_grad_cam", graph = True, params = ("grid_size",))
class ClassLossGradCAM(LossGradCAM):
    loss_name = "class_loss"


@VISUALIZATION_PROVIDERS.register("all_losses_grad_cam", graph = True, params = ("grid_size",))
class AllLossesGradCAM(GradCAMProvider):
    """对任务返回的总损失和各项可求导的分项损失分别绘图。"""

    @staticmethod
    def scores(data):
        return {name: loss for name, loss in data.losses.items() if torch.is_tensor(loss) and loss.requires_grad}


@VISUALIZATION_PROVIDERS.register("classification_grad_cam", graph = True, params = ("grid_size",))
class ClassificationGradCAM(GradCAMProvider):

    @staticmethod
    def scores(data):
        """对各样本的最高类别得分求导。"""
        return {"score": data.predictions.amax(dim = -1).sum()}


@VISUALIZATION_PROVIDERS.register("detection_grad_cam", graph = True, params = ("grid_size",))
class DetectionGradCAM(GradCAMProvider):

    @staticmethod
    def scores(data):
        """对过滤和非极大值抑制前的最高检测得分求导。"""
        _, scores = data.task.decode(data.predictions)
        return {"score": scores.flatten(1).amax(dim = 1).sum()}


"""
—————————————————————————————————————————— 图片与标注 ——————————————————————————————————————————
"""

@VISUALIZATION_PROVIDERS.register("restore_image", requires = ("sample",), dataset_params = ("normalize",))
def restore_image(sample, normalize = None):
    """使用数据集的统计值还原图片，限制到显示范围。"""
    image = sample.detach().cpu().float()
    if normalize is not None:
        image = ops.denormalize_image(image, normalize["mean"], normalize["std"])
    return image.clamp(0, 1)


@VISUALIZATION_PROVIDERS.register(
    "reference_images", requires = ("inputs",), dataset_params = ("normalize",), params = ("extra_images",)
)
def reference_images(inputs, extra_images, normalize = None):
    """从指定层的输入中读取附加参考图。"""
    images = {}
    for title, layer in extra_images.items():
        images[title] = restore_image(inputs[layer], normalize)
    return images


@VISUALIZATION_PROVIDERS.register(
    "grid_images", fields = ("prediction",), dataset_params = ("normalize",), params = ("value_range",)
)
def grid_images(values, normalize = None, value_range = None):
    """还原原样本，其他图片使用指定的数值范围，成组的图片逐张编号。"""
    images = {}
    for name, value in values.items():
        if name == "sample":
            value = restore_image(value, normalize)
        elif value_range is not None:
            value = ops.scale_to_unit(value, *value_range)

        if value.ndim not in (2, 3, 4) or (value.ndim >= 3 and value.size(-3) not in (1, 3, 4)):
            raise ValueError(f"{name} 需要单张或成组的图片，实际形状为 {tuple(value.shape)}")
        if value.ndim == 4:
            for number, image in enumerate(value):
                images[f"{name} {number}"] = image
        else:
            images[name] = value
    return images


@VISUALIZATION_PROVIDERS.register(
    "bounding_box_groups", fields = ("target", "prediction"), requires = ("sample",), dataset_params = ("classes",)
)
def bounding_box_groups(values, sample, classes = None):
    """将各组标注转换为像素坐标和显示文本，预测框默认使用归一化坐标。"""
    image_size = sample.shape[-2:]
    groups = {}
    for name, group in values.items():
        boxes = group["boxes"]
        if group.get("normalized", name == "prediction"):
            boxes = ops.denormalize_boxes(boxes, image_size)

        labels = []
        scores = group.get("scores")
        for index, label in enumerate(group["labels"]):
            text = classes[int(label)] if classes is not None else str(int(label))
            if scores is not None:
                text = f"{text} {float(scores[index]):.2f}"
            labels.append(text)

        color = group.get("color", "green" if name == "target" else "red")
        groups[name] = {"boxes": boxes, "labels": labels, "color": color}
    return groups


"""
—————————————————————————————————————————— 柱状图 ——————————————————————————————————————————
"""

@VISUALIZATION_PROVIDERS.register(
    "bar_values", fields = ("prediction",), dataset_params = ("classes",), params = ("top_k",)
)
def bar_values(values, classes = None, top_k = None):
    """按原始数值绘制，类别名称使用筛选前的索引。"""
    return _bar_groups(values, classes, top_k)


@VISUALIZATION_PROVIDERS.register(
    "probabilities", fields = ("prediction",), dataset_params = ("classes",), params = ("top_k",)
)
def probabilities(values, classes = None, top_k = None):
    """将各组得分转换为概率后再选择最大的 K 项。"""
    vectors = {}
    for name, vector in values.items():
        title = "probabilities" if name == "prediction" else name
        vectors[title] = _probabilities(vector)
    return _bar_groups(vectors, classes, top_k)


def _probabilities(prediction):
    return prediction.float().softmax(dim = -1)


def _bar_groups(vectors, classes, top_k):
    """选取每组向量的数值，按原始索引匹配类别名称。"""
    if top_k is not None and top_k < 1:
        raise ValueError("top_k 必须大于 0")

    groups = {}
    for name, vector in vectors.items():
        if vector.ndim != 1:
            raise ValueError(f"{name} 需要一维向量，实际形状为 {tuple(vector.shape)}")

        values = vector.detach().float().cpu()
        indices = range(len(vector))
        if top_k is not None:
            values, indices = values.topk(min(top_k, len(vector)))
            indices = indices.tolist()

        use_classes = classes is not None and len(classes) == len(vector)
        labels = []
        for index in indices:
            labels.append(classes[index] if use_classes else str(index))
        groups[name] = (values.tolist(), labels)
    return groups


"""
—————————————————————————————————————————— 历史曲线 ——————————————————————————————————————————
"""

@VISUALIZATION_PROVIDERS.register(
    "series", fields = ("train_losses", "val_losses", "metrics", "learning_rates"),
    params = ("names",)
)
def series(values, names = None):
    """默认展示全部历史曲线，names 可进一步筛选显示的曲线组或损失分项。"""
    if names is None:
        names = ("losses", "metrics", "learning_rates")
    training = _series(values["train_losses"])
    validation = _series(values["val_losses"])
    losses = {}
    for name in names:
        if name in values or name == "losses":
            continue

        curves = {}
        if name in training:
            curves["Training"] = training[name]
        if name in validation:
            curves["Validation"] = validation[name]
        if not curves:
            raise ValueError(f"没有找到损失记录：{name}")
        losses[name] = curves

    train = _group_losses(training) if "losses" in names or "train_losses" in names else {}
    val = _group_losses(validation) if "losses" in names or "val_losses" in names else {}
    if "learning_rates" in names and values["learning_rates"]:
        train["Learning rate"] = _series(values["learning_rates"])
    if "metrics" in names and values["metrics"]:
        val["Metrics"] = _series(values["metrics"])
    return train, val, losses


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


"""
—————————————————————————————————————————— 扩散模型验证结果 ——————————————————————————————————————————
"""

@VISUALIZATION_PROVIDERS.register("timestep_losses", requires = ("timestep_mse",))
def timestep_losses(timestep_mse):
    """每个时间步单独绘制一条噪声预测 MSE 曲线。"""
    curves = {}
    for epoch, losses in timestep_mse.items():
        for step, loss in losses.items():
            curves.setdefault(f"t = {step}", {})[epoch] = loss
    return {}, {"Noise MSE": curves}, {}


@VISUALIZATION_PROVIDERS.register("frequency_error", requires = ("spectral_error",))
def frequency_error(spectral_error):
    """每个频带先跨样本累加，再计算误差能量与原图能量之比，0 dB 表示两者相等。"""
    epoch = max(spectral_error)
    stats = spectral_error[epoch]
    energy = stats["energy"]
    ratio = stats["error"] / energy.masked_fill(energy == 0, torch.nan)
    decibels = 10 * torch.log10(ratio.clamp_min(1e-12))

    # 水平和垂直方向最高频率均为 0.5 周期 / 像素
    edges = torch.linspace(0, 0.5 ** 0.5, len(energy) + 1)
    return {
        "epoch": epoch,
        "values": decibels,
        "x_edges": edges,
        "y_labels": stats["steps"],
        "xlabel": "Spatial frequency (cycles / pixel)",
        "ylabel": "Timestep",
        "colorbar_label": "Error / signal (dB)",
        "title": f"Reconstruction error by frequency  ·  Epoch {epoch}"
    }


@VISUALIZATION_PROVIDERS.register("denoising_images", requires = ("denoising_examples",))
def denoising_images(denoising_examples):
    """同一样本逐行对比，误差取各通道绝对误差的均值，所有时间步共用 [0, 1] 范围。"""
    epoch = max(denoising_examples)
    groups = {}
    for index, steps in denoising_examples[epoch].items():
        rows = {}
        for step, (original, noisy, restored) in steps.items():
            rows[f"t = {step}"] = {
                "Original": original,
                "Noisy": noisy,
                "One-step estimate": restored,
                "Absolute error": (restored - original).abs().mean(dim = 0)
            }
        groups[index] = rows
    return epoch, groups


"""
—————————————————————————————————————————— 组合图 ——————————————————————————————————————————
"""

@VISUALIZATION_PROVIDERS.register("layout_paths", requires = (), params = ("items", "sources"))
def layout_paths(items, sources):
    """按样本索引匹配已有图片，所有样本共用同一份历史曲线。"""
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
    groups = {}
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
        groups[index] = paths
    return groups


"""
—————————————————————————————————————————— 转换头调用 ——————————————————————————————————————————
"""

def process_forward(task, batch, predictions, losses, requests, layer_outputs):
    """训练还要继续反向传播，独立前向则在最后一组求导后释放计算图。"""
    data = ForwardData(task, batch, predictions, losses)
    results = {}
    for index, (name, group, provider, params, positions) in enumerate(requests):
        outputs = layer_outputs(name, group)
        if not outputs:
            raise ValueError(f"{name} 没有可求导的层输出，请检查挂载位置")
        component = VISUALIZATION_PROVIDERS.get(provider)
        options = {}
        for key in VISUALIZATION_PROVIDERS.get_metadata(provider).get("params", ()):
            if key in params:
                options[key] = params[key]

        maps = component.compute(
            data, outputs, positions,
            retain_graph = task.training or index + 1 < len(requests),
            **options
        )
        for position, groups in maps.items():
            sample = results.setdefault(name, {}).setdefault(position, {})
            for title, layers in groups.items():
                sample.setdefault(title, {}).update(layers)
    return results


def provider_inputs(name):
    """同步转换头只将处理后的结果交给绘图线程，普通转换头直接读取所需字段。"""
    metadata = VISUALIZATION_PROVIDERS.get_metadata(name)
    if metadata.get("graph"):
        return ("provided",), ()
    fields = metadata.get("fields", ())
    required = metadata.get("requires", () if fields else ("prediction",))
    return (*required, *fields), metadata.get("dataset_params", ())


def convert(name, data, params, options):
    """各转换头共用原始参数，绘图函数只接收剩余的绘图参数。"""
    metadata = VISUALIZATION_PROVIDERS.get_metadata(name)
    arguments = {}
    for key in (*metadata.get("dataset_params", ()), *metadata.get("params", ())):
        if key in params:
            arguments[key] = params[key]
            options.pop(key, None)

    if metadata.get("graph"):
        return data["provided"]

    fields = metadata.get("fields", ())
    for key in metadata.get("requires", () if fields else ("prediction",)):
        arguments[key] = data[key]
    if fields:
        arguments["values"] = {key: data[key] for key in fields}
    return VISUALIZATION_PROVIDERS.get(name)(**arguments)
