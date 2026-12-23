import torch

from datasets.selection import check_indices


"""
—————————————————————————————————————————— 样本索引选择 ——————————————————————————————————————————
"""

class SampleSelector:
    """
        根据实际批次计算样本位置
    """

    def __init__(self, configs, sample_count, batch_count):
        self.configs = configs
        for config in configs.values():
            check_selection(config, sample_count, batch_count)
        self.reset()

    def reset(self, names = None):
        """
            每轮从第一个样本开始，只处理本轮启用的配置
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
        start 是本批第一个样本的序号，count 是本批实际样本数
        max_samples 只限制每批选取的样本数量，不影响指标统计
    """
    mode = config.get("mode", "sample")
    max_samples = config.get("max_samples")

    if mode == "all":
        return range(count)[:max_samples]

    indices = _requested_indices(config, mode)
    if mode == "batch":
        return range(count)[:max_samples] if batch_index in indices else []

    positions = []
    for sample_index in indices:
        if start <= sample_index < start + count:
            positions.append(sample_index - start)
    return positions[:max_samples]


def check_selection(config, sample_count, batch_count):
    """
        在读取批次前检查样本或批次索引，不额外访问样本
    """
    mode = config.get("mode", "sample")
    if mode not in ("sample", "batch", "all"):
        raise ValueError("采样模式必须为 sample、batch 或 all")
    max_samples = config.get("max_samples")
    if max_samples is not None and (type(max_samples) is not int or max_samples <= 0):
        raise ValueError("max_samples 必须为正整数或 null")
    if config.get("sample_indices") is not None and mode != "sample":
        raise ValueError("sample_indices 只能用于 sample 模式")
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


def dataset_indices(config, size, batch_size):
    """
        直接定位指定的样本或批次，保持批次顺序和每批的样本数量限制
    """
    if not batch_size:
        raise ValueError("按数据集索引选样需要指定 batch_size")

    batch_count = (size + batch_size - 1) // batch_size
    check_selection(config, size, batch_count)
    mode = config.get("mode", "sample")
    max_samples = config.get("max_samples")
    indices = []

    if mode == "sample":
        groups = {}
        for index in _requested_indices(config, mode):
            batch = index // batch_size
            groups.setdefault(batch, []).append(index)
        for batch in sorted(groups):
            indices.extend(groups[batch][:max_samples])
        return indices

    if mode == "batch":
        batches = sorted(_requested_indices(config, mode))
    else:
        batches = range(batch_count)

    for batch in batches:
        start = batch * batch_size
        end = min(start + batch_size, size)
        indices.extend(range(start, end)[:max_samples])
    return indices


"""
—————————————————————————————————————————— 批次取样 ——————————————————————————————————————————
"""

def select_samples(batch, batch_index, selector, immediate = ()):
    """
        选择器计算索引，直接从当前批次取样，避免重复读取数据集
    """
    start = selector.start
    count = len(batch[0])
    positions = selector.select(batch_index, count)
    return get_samples(batch, positions, start, immediate)


def get_samples(batch, positions, start = 0, immediate = ()):
    """
        immediate 中的配置在当前批次绘图，相同使用方式的配置共用样本
    """
    samples = {}
    selected = {}
    for name, indices in positions.items():
        selected[name] = {}
        copy = name not in immediate
        for position in indices:
            key = (position, copy)
            if key not in samples:
                sample = get_batch_sample(batch, position)
                value, target = prepare_sample(sample, copy)
                samples[key] = (start + position, value, target)
            selected[name][position] = samples[key]
    return selected


def get_batch_sample(batch, position):
    """
        按批内位置获取展示数据和可选标注
    """
    inputs, targets = batch
    target = targets[position] if targets is not None else None
    return inputs[position], target


def prepare_sample(sample, copy):
    """
        保留原始样本结构，跨批缓存时只拷贝选中的张量切片
    """
    if torch.is_tensor(sample):
        return sample.detach().to("cpu", copy = copy)
    if isinstance(sample, dict):
        return {name: prepare_sample(value, copy) for name, value in sample.items()}
    if isinstance(sample, tuple):
        return tuple(prepare_sample(value, copy) for value in sample)
    if isinstance(sample, list):
        return [prepare_sample(value, copy) for value in sample]
    return sample
