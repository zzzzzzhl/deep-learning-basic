import torch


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
