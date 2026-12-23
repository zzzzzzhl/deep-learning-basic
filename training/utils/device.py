import os

import torch


_AUTO = (None, "auto")


def get_num_workers(num_workers = "auto", cpu_threads = "auto"):
    """手动指定时保留原值，自动分配时最多使用一半核心，上限为 4 个进程。"""
    if num_workers not in _AUTO:
        return num_workers

    cores = _available_cpus()
    reserved = 1 if cpu_threads in _AUTO else cpu_threads
    available = max(0, cores - reserved)
    return min(4, cores // 2, available)


def set_cpu_threads(cpu_threads = "auto", interop_threads = "auto", num_workers = 0):
    """
        @param cpu_threads 算子内部线程数，自动分配时为数据加载进程留出核心
        @param interop_threads 算子之间的并行线程数，同一进程只能设置一次
        @param num_workers 数据加载进程数
    """
    if cpu_threads in _AUTO:
        available = max(1, _available_cpus() - num_workers)
        cpu_threads = min(available, torch.get_num_threads())
    torch.set_num_threads(cpu_threads)

    automatic = interop_threads in _AUTO
    target = 1 if automatic else interop_threads
    if target != torch.get_num_interop_threads():
        try:
            torch.set_num_interop_threads(target)
        except RuntimeError:
            # 自动模式沿用已初始化的线程数，手动配置冲突时保留报错
            if not automatic:
                raise

    return torch.get_num_threads(), torch.get_num_interop_threads()


def get_device(device="auto"):
    """手动指定设备优先，自动选择时依次尝试 CUDA、MPS、CPU。"""
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def move_to_device(batch, device):
    """递归移动批次中的张量，保留文件名等非张量数据。"""
    if isinstance(batch, torch.Tensor):
        return batch.to(device)
    if isinstance(batch, dict):
        return {key: move_to_device(value, device) for key, value in batch.items()}
    if isinstance(batch, list):
        return [move_to_device(item, device) for item in batch]
    if isinstance(batch, tuple):
        return tuple(move_to_device(item, device) for item in batch)
    return batch


def _available_cpus():
    """优先使用当前进程可用的逻辑核心数。"""
    if hasattr(os, "process_cpu_count"):
        return os.process_cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1
