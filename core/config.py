import yaml
from pathlib import Path

"""
    读取配置文件
"""
def load_config(config_path):
    config_path = Path(config_path).resolve()

    with open(config_path, "r", encoding = "utf-8") as f:
        config = yaml.safe_load(f)

    # 默认记录日志并在训练结束时保存 last.pt，显式配置优先。
    callbacks = list(config.get("callbacks") or [])
    if not any(item["type"] == "logger" for item in callbacks):
        callbacks.insert(0, {"type": "logger"})
    if not any(item["type"] == "checkpoint" for item in callbacks):
        callbacks.append({"type": "checkpoint"})
    config["callbacks"] = []
    for item in callbacks:
        callback = item.copy()
        if not callback.pop("enabled", True):
            continue
        config["callbacks"].append(callback)

        # 只解析回调输出路径，数据集等其他路径保持原样。
        if callback["type"] == "checkpoint":
            key, default = "save_dir", "outputs/checkpoints"
        elif callback["type"] == "logger":
            key, default = "log_file", "outputs/train.log"
        else:
            continue

        path = callback.get(key, default)
        if path is not None:
            callback[key] = str(config_path.parent / path)

    return config
