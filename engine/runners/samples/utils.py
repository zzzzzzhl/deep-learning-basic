import torch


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
