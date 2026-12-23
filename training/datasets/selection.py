def select_dataset_indices(size, mode, index, batch_size, batch_indices = None):
    """
        根据评测范围返回样本索引，None 表示使用全部数据
    """
    if batch_indices is not None and mode != "batch":
        raise ValueError("评测的 batch_indices 只能用于 batch 模式")
    if mode == "all":
        return None

    if mode == "sample":
        check_indices([index], size, mode)
        return [index]
    if mode != "batch":
        raise ValueError("评测模式必须为 all、sample 或 batch")

    if batch_indices is None:
        batch_indices = [index]
    batch_count = (size + batch_size - 1) // batch_size
    check_indices(batch_indices, batch_count, mode)

    # 保持测试集顺序，确保不满一批的样本仍在最后
    indices = []
    for batch_index in sorted(batch_indices):
        start = batch_index * batch_size
        end = min(start + batch_size, size)
        indices.extend(range(start, end))
    return indices


def check_indices(indices, limit, mode):
    """
        样本和批次均使用从 0 开始的索引
    """
    if not isinstance(indices, (list, tuple)) or not indices:
        raise ValueError(f"{mode} 索引必须为非空列表")
    for index in indices:
        if type(index) is not int or not 0 <= index < limit:
            raise IndexError(f"{mode} 索引 {index} 超出范围，共 {limit} 个")
    if len(set(indices)) != len(indices):
        raise ValueError(f"{mode} 索引不能重复")
