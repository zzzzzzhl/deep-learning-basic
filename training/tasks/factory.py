from core import LOSSES, METRICS, builder


"""
—————————————————————————————————————————— 损失与指标构建 ——————————————————————————————————————————
"""

def build_loss(config, **kwargs):
    return builder.build(config, LOSSES, **kwargs)


def build_metrics(configs):
    metrics = {}
    for item in configs:
        if isinstance(item, str):
            config = {"type": item}
        else:
            config = item.copy()

        name = config.pop("name", config["type"].lower())
        if name in metrics:
            raise ValueError(f"指标名称重复，请配置不同的 name 字段：{name}")
        metrics[name] = builder.build(config, METRICS)
    return metrics
