from functools import partial
from inspect import isfunction
from pathlib import Path

from core import CALLBACKS
from core.builder import merge_component_config, resolve_component, split_param


"""
—————————————————————————————————————————— 回调配置 ——————————————————————————————————————————
"""

LIFECYCLE_EVENTS = {
    "train": ("on_train_begin", "on_train_end", "on_cleanup"),
    "eval": ("on_test_begin", "on_test_end", "on_cleanup")
}


def build_callback_config(config, settings):
    """
        将构造参数写入 callbacks，将执行规则写入 monitors，返回日志使用的完整配置
    """
    items = {
        "loss": {"func": "loss", "stage": "train"},
        "train_logger": {
            "func": "logger",
            "stage": "train",
            "log_file": "outputs/train.log"
        },
        "eval_logger": {
            "func": "logger",
            "stage": "eval",
            "log_file": "outputs/evaluate.log"
        },
        "checkpoint": {"func": "checkpoint", "stage": "train"}
    }
    for name, item in (config or {}).items():
        default = items.get(name, {})
        if "func" in item and item["func"] != default.get("func"):
            default = {}
        items[name] = merge_component_config(default, item)

    for name, item in items.items():
        if not item.get("enabled", True):
            continue

        func, params = split_param(item, "func", name)
        _, component, params = resolve_component({**params, "type": func}, CALLBACKS)
        if func == "checkpoint":
            defaults = {"interval": 0, "save_best": False, "save_last": True}
            params = {**defaults, **params}
        items[name] = {"func": func, **params}

        params.pop("enabled", None)
        stage = params.pop("stage", "train")
        trigger = params.pop("trigger", {})
        stage = trigger.get("stage", stage)
        if stage not in settings["callbacks"]:
            raise ValueError(f"{name} 的 stage 必须为 train 或 eval")
        supported_stage = getattr(component, "supported_stage", None)
        if supported_stage is not None and stage != supported_stage:
            raise ValueError(f"{name} 回调仅支持 {supported_stage} 阶段")

        if func == "checkpoint":
            actions = _checkpoint_actions(params, trigger)
        else:
            actions = callback_actions(component, stage, trigger)

        if actions:
            settings["callbacks"][stage][name] = {"func": func, **params}
            monitor = settings["monitors"][stage].setdefault(name, {})
            monitor["callback"] = actions

    return items


def callback_actions(component, stage, trigger):
    """
        指定事件时调用对应方法，未指定时使用回调实现的各个事件
    """
    interval = trigger.get("interval", 1)
    if interval <= 0:
        return []

    event = trigger.get("event")
    lifecycle = LIFECYCLE_EVENTS[stage]
    if isfunction(component):
        event = event or ("on_epoch_end" if stage == "train" else "on_test_end")
        if event in lifecycle:
            interval = 1
        return [{"event": event, "func": "__call__", "interval": interval}]

    # 类回调指定触发事件时，仍保留自身的初始化和清理方法
    actions = []
    for method in lifecycle:
        if method != event and hasattr(component, method):
            actions.append({"event": method, "func": method, "interval": 1})

    if event:
        if event in lifecycle:
            interval = 1
        actions.append({"event": event, "func": trigger.get("func", event), "interval": interval})
        return actions

    events = ["on_batch_begin", "on_batch_end", "on_sample_begin", "on_sample_end"]
    if stage == "train":
        events.extend(["on_epoch_begin", "on_loss", "on_epoch_collect", "on_epoch_end", "on_best_val_loss"])
    for method in events:
        if hasattr(component, method):
            actions.append({"event": method, "func": method, "interval": interval})
    return actions


def _checkpoint_actions(params, trigger):
    """
        定期保存、验证损失改善和训练结束分别触发，互不影响
    """
    interval = params.pop("interval")
    interval = trigger.get("interval", interval)
    actions = []
    if params.pop("save_best"):
        actions.append({"event": "on_best_val_loss", "func": "save_best", "interval": 1})
    if interval > 0:
        actions.append({"event": "on_epoch_end", "func": "save_epoch", "interval": interval})
    if params.pop("save_last"):
        actions.append({"event": "on_train_end", "func": "save_last", "interval": 1})
    return actions


"""
—————————————————————————————————————————— 回调构建 ——————————————————————————————————————————
"""

def build_callbacks(config, directory = None):
    """
        类回调创建实例，函数回调只绑定配置参数，在对应事件触发时执行
    """
    callbacks = {}
    for name, item in config.items():
        func, params = split_param(item, "func")
        component = CALLBACKS.get(func)
        if directory is not None:
            for key in ("log_file", "save_dir"):
                if params.get(key) is not None:
                    params[key] = str(Path(directory) / params[key])
        if isfunction(component):
            callbacks[name] = partial(component, **params)
        else:
            callbacks[name] = component(**params)
    return callbacks
