from pathlib import Path

from core import Config, RENDERERS, builder
from .callbacks.factory import LIFECYCLE_EVENTS, build_callback_config
from .hooks.captures import DEFAULT_FIELDS, get_capture_fields
from .renderer import Renderer, drawing_inputs


"""
—————————————————————————————————————————— 监控配置 ——————————————————————————————————————————

    @param trigger 默认触发阶段、事件和间隔
    @param func 回调、钩子或绘图组件的注册名，省略时使用配置项名称
    @param fields 按字段名配置采集参数，例如 gradients 的 targets 指定求导目标
    @param targets 特征图指定逐层转换函数，Grad-CAM 指定求导目标，曲线指定数据组或单项损失名
    @param requires 绘图组件声明的固定输入，按需补充数据处理函数与钩子依赖
    @param dataset_params 从数据集读取并补充到 params 的参数名
    @param data 样本来源 data_source 和选取范围
    @param hooks 指定挂载层和注册函数 func，默认在前向计算后执行
    @param phase 普通函数默认用于正常批次 batch，val 用于训练中验证，extra 用于额外推理
    @param capture 可视化项的采集时机，render 可单独设置绘图时机，省略时跟随采集
    @param hook 绘图所需的网络层和函数，梯度采集默认使用组件的求导目标
    @param forward_mode reuse 复用当前前向，extra 单独推理
    @param scope 采集记录的保留范围，temporary 在采集事件的回调结束后释放
    @param output 绘图保存目录
    @param params 传给绘图方法的参数，用户配置优先
    @param history 读取历史记录，无需采集样本
    @param composite 按 params.items 引用同一阶段已生成的图片，无需额外推理
"""

SPATIAL_FEATURES = {
    "trigger": {"stage": "train", "event": None, "interval": 1},
    "requires": ("sample",),
    "hook": {
        "layers": "block",
        "func": "capture"
    },
    "dataset_params": ("normalize",)
}

FEATURE_MAP = {
    **SPATIAL_FEATURES,
    "targets": ("features",),
    "output": {"save_dir": "outputs/features"}
}

ATTENTION_MAP = {
    **SPATIAL_FEATURES,
    "output": {"save_dir": "outputs/attention"}
}

GRAD_CAM = {
    "trigger": {"stage": "train", "event": None, "interval": 1},
    "requires": ("sample",),
    "dataset_params": ("normalize",),
    "hook": {
        "layers": "block",
        "func": {
            "type": "capture",
            "fields": {
                "features": {},
                "gradients": {"targets": ["score"]}
            }
        }
    },
    "output": {"save_dir": "outputs/grad_cam"}
}

BAR_CHART = {
    "trigger": {"stage": "eval", "event": None, "interval": 1},
    "targets": ("prediction",),
    "dataset_params": ("classes",),
    "output": {"save_dir": "outputs/bar_chart"}
}

IMAGE_GRID = {
    "trigger": {"stage": "eval", "event": None, "interval": 1},
    "targets": ("prediction",),
    "dataset_params": ("normalize",),
    "output": {"save_dir": "outputs/image_grid"}
}

HEATMAP = {
    "trigger": {"stage": "eval", "event": None, "interval": 1},
    "targets": ("prediction",),
    "output": {"save_dir": "outputs/heatmap"}
}

BOUNDING_BOX = {
    "trigger": {"stage": "eval", "event": None, "interval": 1},
    "requires": ("sample",),
    "targets": ("target", "prediction"),
    "dataset_params": ("classes", "normalize"),
    "output": {"save_dir": "outputs/predictions"}
}

CURVE = {
    "history": True,
    "trigger": {"stage": "train", "event": "on_train_end", "interval": 1},
    "targets": ("losses", "metrics", "learning_rates"),
    "output": {"save_dir": "outputs/curves"}
}


LAYOUT = {
    "composite": True,
    "trigger": {"stage": "train", "event": "on_train_end", "interval": 1},
    "output": {"save_dir": "outputs/layout"}
}


RENDERERS.register("layout", **LAYOUT)(Renderer.draw_layout)
RENDERERS.register("bar_chart", **BAR_CHART)(Renderer.draw_bar_chart)
RENDERERS.register("image_grid", **IMAGE_GRID)(Renderer.draw_image_grid)
RENDERERS.register("heatmap", **HEATMAP)(Renderer.draw_heatmap)
RENDERERS.register("bounding_box", **BOUNDING_BOX)(Renderer.draw_bounding_box)
RENDERERS.register("curve", **CURVE)(Renderer.draw_curve)
RENDERERS.register("feature_map", **FEATURE_MAP)(Renderer.draw_feature_map)
RENDERERS.register("attention_map", **ATTENTION_MAP)(Renderer.draw_attention_map)
RENDERERS.register("grad_cam", **GRAD_CAM)(Renderer.draw_grad_cam)


"""
—————————————————————————————————————————— 阶段配置 ——————————————————————————————————————————
"""

def build_monitoring_config(config):
    """
        hooks 和 callbacks 分别保存挂载参数和构造参数，monitors 保存执行时机和数据需求
    """
    visualization = _visualization_config(config.get("visualization"))
    config["visualization"] = visualization
    settings = {
        "hooks": {"train": [], "eval": []},
        "callbacks": {"train": {}, "eval": {}},
        "monitors": {"train": {}, "eval": {}}
    }

    # 先登记普通函数，采集函数与绘图所需的字段合并后再挂载
    requests = {}
    for name, item in (config.get("hooks") or {}).items():
        if not item.get("enabled", True):
            requests[name] = item
            continue

        func = item.get("func", name)
        if get_capture_fields(func) is None:
            _add_function(name, item, func, settings)
            continue

        event, request = builder.split_param(item, "event", "forward")
        if event != "forward":
            raise ValueError("capture 挂载在前向事件上，梯度采集请在 fields 中指定 gradients")
        request["func"] = func
        requests[name] = request

    config["callbacks"] = build_callback_config(config.get("callbacks"), settings)
    _add_visualization(visualization, requests, settings)
    return settings


def _add_function(name, item, func, settings):
    """
        event 是模型层的触发事件，trigger 决定在哪个场景和轮次执行
    """
    trigger = item.get("trigger", {})
    stage = _hook_stage(item)
    phase = trigger.get("phase", "batch")
    interval = trigger.get("interval", 1)
    if interval <= 0:
        return
    _check_phase(stage, phase)

    settings["monitors"][stage][name] = {"hook": {"phase": phase, "interval": interval}}
    target = _layer_config(item)
    event = item.get("event", "forward")
    group = _hook_group(settings["hooks"][stage], target, event, ordered = True)
    group["func"][name] = func


def _check_phase(stage, phase):
    if phase not in ("batch", "val", "extra"):
        raise ValueError("函数的 phase 应为 batch、val 或 extra")
    if phase == "val" and stage != "train":
        raise ValueError("val 只用于训练中的验证，独立评测请使用 stage: eval")


def _add_visualization(visualization, requests, settings):
    """
        绘图按需生成采集函数，也可以通过 data.hook 引用已有的采集配置
    """
    referenced = set()
    layouts = []
    for name, item in visualization.items():
        if not item.get("enabled", True):
            continue

        base = RENDERERS.get_metadata(item["func"])
        if base.get("composite"):
            layouts.append((name, base, item))
            continue
        if base.get("history"):
            _add_summary(settings, name, base, item)
            continue

        key = item.get("data", {}).get("hook")
        if key is None and name in requests:
            key = name
        request = requests[key] if key is not None else {}
        if not request.get("enabled", True):
            continue

        stage = _add_sample_monitor(name, request, base, item, settings)
        if key is not None and stage == _hook_stage(request):
            referenced.add(key)

    for name, request in requests.items():
        if name not in referenced and request.get("enabled", True):
            _add_sample_monitor(name, request, {}, {}, settings)

    # 组合图最后执行，配置中的书写顺序不影响原图生成
    for name, base, item in layouts:
        _add_summary(settings, name, base, item)


def _add_summary(settings, name, base, item):
    trigger = Config.merge_config(base["trigger"], item.get("trigger", {}))
    stage = trigger.pop("stage")
    stage = item.get("stage", stage)
    if stage == "eval" and "event" not in item.get("trigger", {}):
        trigger["event"] = "on_test_end"
    render = Config.merge_config(trigger, item.get("render", {}))
    if render["interval"] > 0:
        _add_drawing(settings, stage, name, base, item, render)


def _hook_stage(item):
    return item.get("trigger", {}).get("stage", item.get("stage", "train"))


def _hook_group(groups, target, event, ordered = False):
    """
        用户函数只合并相邻配置，保证单层和多层交替出现时仍按声明顺序执行
        采集请求可以复用任意匹配的组，挂载时再按实际层去重
    """
    candidates = groups[-1:] if ordered else groups
    for group in candidates:
        if group["event"] == event and group["target"] == target:
            return group

    group = {"target": target, "event": event, "func": {}}
    groups.append(group)
    return group


def _layer_config(config):
    layers = {}
    if "model" in config:
        layers["model"] = config["model"]
    if "layer" in config:
        layers["layer"] = config["layer"]
    else:
        layers["layers"] = config.get("layers", "block")
        if "layer_names" in config:
            layers["layer_names"] = config["layer_names"]
    return layers


def _visualization_config(config):
    """省略配置时绘制损失曲线，显式传入空字典时关闭全部绘图。"""
    if config == {}:
        return {}

    visualization = {}
    for name, item in (config or {}).items():
        visualization[name] = {"func": name, **item}

    for item in visualization.values():
        if item["func"] == "curve":
            return visualization
    return {"curve": {"func": "curve"}, **visualization}


def _layout_sources(params, callbacks):
    items = params.get("items")
    if not items:
        raise ValueError("组合绘图需要配置 params.items")
    sources = []
    for item in items:
        name = item.partition(".")[0]
        renderer = callbacks.get(name, {}).get("renderer")
        if not renderer or RENDERERS.get_metadata(renderer).get("composite"):
            raise ValueError(f"当前阶段找不到绘图项：{name}")
        if name not in sources:
            sources.append(name)
    return sources


def _add_drawing(settings, stage, name, base, item, render, data_source = None):
    """
        每个绘图项注册一个回调，采集和绘图通过监控项名称关联
    """
    callbacks = settings["callbacks"][stage]
    if name in callbacks:
        raise ValueError(f"同一阶段的回调重名：{name}")

    params = Config.merge_config(base.get("params", {}), item.get("params", {}))
    requires, dataset_params = drawing_inputs(base, item, params)
    fields = get_capture_fields(base.get("hook", {}).get("func"))
    requires.extend(fields or {})
    output = Config.merge_config(base["output"], item.get("output", {}))
    if base.get("composite"):
        render["sources"] = _layout_sources(params, callbacks)
        if "save_dir" not in item.get("output", {}):
            output["save_dir"] = str(Path(output["save_dir"]).with_name(name))
    if data_source == "val" and "save_dir" not in item.get("output", {}):
        output["save_dir"] = str(Path(output["save_dir"]) / "val")

    callbacks[name] = {
        "func": "visualization",
        "renderer": item["func"],
        "params": params,
        "save_dir": output["save_dir"]
    }
    if render["event"] in LIFECYCLE_EVENTS[stage]:
        render["interval"] = 1
    render["func"] = "render"
    render["requires"] = tuple(dict.fromkeys(requires))
    render["dataset_params"] = tuple(dict.fromkeys(dataset_params))
    monitor = settings["monitors"][stage].setdefault(name, {})
    monitor["callback"] = [render]


"""
—————————————————————————————————————————— 样本采集配置 ——————————————————————————————————————————
"""

def _add_sample_monitor(name, request, base, item, settings):
    """
        先读取绘图默认值，再合并独立采集函数和当前绘图项的参数
    """
    defaults = base.get("hook", {})
    config = Config.merge_config(base.get("trigger", {}), defaults, recursive = False)
    for source in (request, item):
        config.update(source)
        config.update(source.get("data", {}))
        config.update(source.get("hook", {}))
        config.update(source.get("trigger", {}))

    fields = {}
    for hook in (defaults, request, item.get("hook", {})):
        params = get_capture_fields(hook.get("func"))
        if params:
            fields = Config.merge_config(fields, params)

    if "gradients" in fields and "targets" in item and "targets" not in base:
        fields["gradients"] = {**fields["gradients"], "targets": item["targets"]}
    if item.get("params", {}).get("extra_images"):
        fields.setdefault("inputs", {})

    stage, capture, render = _sample_timing(config, item)
    if capture["interval"] <= 0 or not (fields or render):
        return stage
    if name in settings["monitors"][stage]:
        raise ValueError(f"同一阶段的监控项重名：{name}")

    capture["samples"] = _sample_config(config, stage, capture, render)
    if fields:
        group = _hook_group(settings["hooks"][stage], _layer_config(config), "forward")
        if fields == DEFAULT_FIELDS:
            group["func"][name] = "capture"
        else:
            group["func"][name] = {"type": "capture", "fields": Config.copy_config(fields)}
        settings["monitors"][stage][name] = {"hook": capture}

    if render:
        source = capture["samples"]["data_source"]
        # 只使用样本和任务输出的回调自行选样，无需挂载模型层
        if not fields:
            render["capture"] = capture
        _add_drawing(settings, stage, name, base, item, render, source)

    return stage


def _sample_timing(config, item):
    """
        采集和绘图分别读取本项的 capture 和 render
    """
    stage = config.get("stage", "train")
    defaults = {
        "event": config.get("event"),
        "interval": config.get("interval", 1),
        "forward_mode": config.get("forward_mode")
    }
    phase = config.get("phase")
    if phase is not None:
        _check_phase(stage, phase)
        defaults["forward_mode"] = "extra" if phase == "extra" else "reuse"
        if phase == "val":
            config["data_source"] = "val"

    capture = Config.merge_config(defaults, config.get("capture", {}))
    if capture["event"] is None:
        by_batch = config.get("scope") == "batch" or config.get("mode") == "all"
        if stage == "eval":
            capture["event"] = "on_test_end" if capture["forward_mode"] == "extra" else "on_batch_end"
        else:
            capture["event"] = "on_batch_end" if by_batch else "on_epoch_end"

    if capture["forward_mode"] is None:
        extra = item and stage == "train" and capture["event"] != "on_batch_end"
        capture["forward_mode"] = "extra" if extra else "reuse"

    render = None
    if item:
        defaults = {"event": capture["event"], "interval": capture["interval"]}
        render = Config.merge_config(defaults, item.get("render", {}))
        if render["interval"] <= 0:
            render = None

    return stage, capture, render


def _sample_config(config, stage, capture, render):
    """
        只保留数据来源、样本范围和缓存方式
    """
    train = stage == "train"
    event = capture["event"]
    render = render or capture
    forward_mode = capture["forward_mode"]
    sample = {
        "data_source": config.get("data_source", "train" if train else "test"),
        "scope": config.get("scope", "temporary"),
        "fixed": config.get("fixed", forward_mode == "extra" and event != "on_batch_end"),
        "mode": config.get("mode", "sample"),
        "index": config.get("index", 0)
    }
    for key in ("sample_indices", "batch_indices", "max_samples"):
        if key in config:
            sample[key] = config[key]

    events = ("on_batch_end", "on_epoch_end", "on_train_end") if train else ("on_batch_end", "on_test_end")
    sources = ("train", "val") if train else ("test",)
    if event not in events or render["event"] not in events:
        raise ValueError("采集和绘图事件必须属于当前阶段")
    if events.index(render["event"]) < events.index(event):
        raise ValueError("绘图事件不能早于采集事件")
    if sample["data_source"] not in sources:
        raise ValueError("训练期间只能选择 train 或 val，独立评测只能选择 test")
    if sample["mode"] == "all" and capture["interval"] > 0:
        if render["event"] != "on_batch_end" or capture["interval"] % render["interval"] != 0:
            raise ValueError("全量采样需要按批处理，避免缓存整个数据集")
    if forward_mode not in ("reuse", "extra"):
        raise ValueError("forward_mode 必须为 reuse 或 extra")
    if sample["fixed"] and forward_mode == "reuse":
        raise ValueError("复用前向只能使用当前批次，固定缓存样本请使用 forward_mode: extra")
    if sample["fixed"] and event == "on_batch_end":
        raise ValueError("按批采集请使用当前批次的样本")
    if sample["scope"] == "batch" and event != "on_batch_end":
        raise ValueError("batch 数据只保留到 on_batch_end")
    if sample["scope"] == "epoch" and (not train or event == "on_train_end"):
        raise ValueError("epoch 数据只保留到训练阶段的 on_epoch_end")

    return sample
