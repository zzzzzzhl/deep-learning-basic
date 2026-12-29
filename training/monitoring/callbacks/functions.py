from pathlib import Path

import torch

from core import CALLBACKS
from ..renderer import Renderer


"""
—————————————————————————————————————————— 日志回调函数 ——————————————————————————————————————————

    函数回调在指定事件接收当前 Runner，其他参数由配置传入
"""

@CALLBACKS.register("print_epoch")
def print_epoch(trainer):
    """直接在终端打印本轮训练结果。"""
    print(format_epoch(trainer))


def format_epoch(trainer):
    """日志和终端共用本轮的损失与指标。"""
    monitor = trainer.monitor
    train = monitor.get_data("train_losses", "epoch")
    val = monitor.get_data("val_losses", "epoch")
    message = f"Epoch {trainer.epoch}"
    if train:
        message += f" Train Loss: {train['loss']:.4f}"
    if val:
        message += f" Val Loss: {val['loss']:.4f}"
    for name, value in monitor.get_data("metrics", "epoch", {}).items():
        message += f" {name}: {value:.4f}"
    return message


"""
—————————————————————————————————————————— 权重保存 ——————————————————————————————————————————
"""

def save_checkpoint(trainer, path):
    """保存继续训练所需的参数和数据集归一化信息。"""
    path = Path(path)
    path.parent.mkdir(parents = True, exist_ok = True)
    checkpoint = {
        "epoch": trainer.epoch,
        "best_val_loss": trainer.best_val_loss,
        "task": trainer.task.state_dict(),
        "optimizer": trainer.optimizer.state_dict(),
        "scheduler": (
            trainer.scheduler.state_dict()
            if trainer.scheduler is not None else None
        )
    }

    # 只保存归一化参数，独立评测时无需再次读取训练集
    data = (trainer.config or {}).get("data", {})
    if data.get("normalize") is not None:
        checkpoint["normalize"] = data["normalize"]

    torch.save(checkpoint, path)


"""
—————————————————————————————————————————— 图片生成 ——————————————————————————————————————————
"""

@CALLBACKS.register("sample_images")
def sample_images(evaluator, num_samples, image_shape, save_dir, columns = 4, seed = None):
    """
        测试结束后生成一组图片，沿用测试集的归一化参数还原像素值

        @param image_shape 单张图片的形状 [C, H, W]
        @param seed 固定整个采样过程的随机数序列
    """
    device = evaluator.device
    devices = [] if device.type == "cpu" else [device]
    with torch.random.fork_rng(devices = devices, device_type = device.type):
        if seed is not None:
            torch.manual_seed(seed)
        images = evaluator.task.sample((num_samples, *image_shape))

    params = {
        "save_dir": save_dir,
        "columns": columns,
        "normalize": evaluator.data_manager.get_context("normalize", "test")
    }
    Renderer.draw("image_grid", {"sample": images}, params, provider = "restore_image")
