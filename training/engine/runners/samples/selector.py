from datasets.selection import check_indices


"""
—————————————————————————————————————————— 样本索引选择 ——————————————————————————————————————————
"""

class SampleSelector:
    """
        固定样本按数据集顺序计算一次索引，普通样本按实际批次计算位置
    """

    def __init__(self, configs, sample_count, batch_count, batch_size = None):
        self.configs = {}
        self.fixed_indices = {}

        for name, config in configs.items():
            if config.get("fixed", False):
                self.fixed_indices[name] = _fixed_indices(config, sample_count, batch_size)
            else:
                check_selection(config, sample_count, batch_count)
                self.configs[name] = config

        self.reset()

    def reset(self, names = None):
        """
            每轮从第一个样本开始，只选择本轮需要绘图的配置
        """
        self.start = 0
        self.active_names = []
        for name in self.configs:
            if names is None or name in names:
                self.active_names.append(name)

    def select(self, batch_index, batch_size):
        """
            按配置名返回批内索引，batch_size 为当前批次的实际样本数
        """
        selected = {}
        for name in self.active_names:
            config = self.configs[name]
            positions = select_positions(config, batch_index, self.start, batch_size)
            if positions:
                selected[name] = list(positions)

        self.start += batch_size
        return selected


"""
—————————————————————————————————————————— 批内位置与索引检查 ——————————————————————————————————————————
"""

def select_positions(config, batch_index, start, count):
    """
        根据本轮的实际输入顺序，返回选中样本在当前批次中的位置
        start 是本批第一张图片的序号，count 是本批实际图片数
        max_images 只限制每批绘图数量，不影响指标统计
    """
    mode = config.get("mode", "image")
    max_images = config.get("max_images")

    if mode == "batch" and batch_index not in _requested_indices(config, mode):
        return []
    if mode in ("batch", "all"):
        return range(count)[:max_images]

    indices = _requested_indices(config, mode)
    positions = []
    for image_index in indices:
        if start <= image_index < start + count:
            positions.append(image_index - start)
    return positions[:max_images]


def check_selection(config, sample_count, batch_count):
    """
        在读取批次前检查图片或批次索引，不额外访问样本
    """
    mode = config.get("mode", "image")
    if mode not in ("image", "batch", "all"):
        raise ValueError("可视化模式必须为 image、batch 或 all")
    max_images = config.get("max_images")
    if max_images is not None and (type(max_images) is not int or max_images <= 0):
        raise ValueError("max_images 必须为正整数或 null")
    if config.get("image_indices") is not None and mode != "image":
        raise ValueError("image_indices 只能用于 image 模式")
    if config.get("batch_indices") is not None and mode != "batch":
        raise ValueError("batch_indices 只能用于 batch 模式")
    if mode == "all":
        return

    limit = batch_count if mode == "batch" else sample_count
    check_indices(_requested_indices(config, mode), limit, mode)


"""
—————————————————————————————————————————— 内部索引计算 ——————————————————————————————————————————
"""

def _requested_indices(config, mode):
    """
        优先使用索引列表，未指定时使用单个 index
    """
    indices = config.get(f"{mode}_indices")
    if indices is None:
        return [config.get("index", 0)]
    return indices


def _fixed_indices(config, size, batch_size):
    """
        直接定位指定的图片或批次，保持批次顺序和每批的图片数量限制
    """
    if not batch_size:
        raise ValueError("固定样本需要指定 batch_size")

    batch_count = (size + batch_size - 1) // batch_size
    check_selection(config, size, batch_count)
    mode = config.get("mode", "image")
    max_images = config.get("max_images")
    indices = []

    if mode == "image":
        groups = {}
        for index in _requested_indices(config, mode):
            batch = index // batch_size
            groups.setdefault(batch, []).append(index)
        for batch in sorted(groups):
            indices.extend(groups[batch][:max_images])
        return indices

    if mode == "batch":
        batches = sorted(_requested_indices(config, mode))
    else:
        batches = range(batch_count)

    for batch in batches:
        start = batch * batch_size
        end = min(start + batch_size, size)
        indices.extend(range(start, end)[:max_images])
    return indices
