"""
—————————————————————————————————————————— 权重名称映射 ——————————————————————————————————————————
"""

def map_layers(state_dict, layers):
    """
        根据层名称映射该层下的所有参数
    """
    weights = {}

    for name, value in state_dict.items():
        source, _, suffix = name.rpartition(".")

        # 优先匹配当前层，也允许指定整个父模块
        while source not in layers and "." in source:
            source, _, child = source.rpartition(".")
            suffix = child + "." + suffix

        if source not in layers:
            continue

        target = layers[source]
        new_name = suffix
        if target:
            new_name = target + "." + suffix

        if new_name in weights:
            raise ValueError(f"权重名称重复：{new_name}")

        weights[new_name] = value

    if not weights:
        raise ValueError("没有匹配到任何权重")

    return weights


def match_layers(model, state_dict, match_mode = "shape"):
    """
        生成源层到目标层的映射关系
        order：按层顺序匹配
        shape：按参数名称和形状匹配
    """
    source_layers = get_layer_shapes(state_dict)
    target_layers = get_layer_shapes(model.state_dict())

    if match_mode == "order":
        return _match_by_order(source_layers, target_layers)

    if match_mode == "shape":
        return _match_by_shape(source_layers, target_layers)

    raise ValueError(f"不支持的权重匹配方式：{match_mode}")


"""
—————————————————————————————————————————— 层参数与匹配规则 ——————————————————————————————————————————
"""

def get_layer_shapes(state_dict):
    """
        获取每一层的参数名称和形状
    """
    layers = {}

    for name, value in state_dict.items():
        layer_name, _, param_name = name.rpartition(".")

        layers.setdefault(layer_name, {})[param_name] = value.shape

    return layers


def _match_by_order(source_layers, target_layers):
    """
        按层在权重字典中首次出现的顺序逐层匹配
    """
    if len(source_layers) != len(target_layers):
        raise ValueError(
            f"层数不一致，预训练权重有 {len(source_layers)} 层，"
            f"目标模型有 {len(target_layers)} 层"
        )

    mapping = {}
    pairs = zip(source_layers, target_layers, strict = True)

    for index, (source, target) in enumerate(pairs, start = 1):
        if source_layers[source] != target_layers[target]:
            raise ValueError(
                f"第 {index} 层参数名称或形状不一致，"
                f"源层 {source} {source_layers[source]}，"
                f"目标层 {target} {target_layers[target]}"
            )

        mapping[source] = target

    return mapping


def _match_by_shape(source_layers, target_layers):
    """
        根据参数名称和形状寻找唯一匹配的源层
    """
    mapping = {}

    for target, target_shape in target_layers.items():
        matches = []

        for source, source_shape in source_layers.items():
            if source_shape == target_shape:
                matches.append(source)

        if len(matches) != 1:
            raise ValueError(f"{target} 匹配到 {len(matches)} 个候选层")

        source = matches[0]

        if source in mapping:
            raise ValueError(f"{source} 被重复匹配")

        mapping[source] = target

    return mapping
