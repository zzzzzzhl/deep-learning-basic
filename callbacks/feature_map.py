from pathlib import Path

import torch
from torchvision.utils import save_image

from core import CALLBACKS, Callback
from utils.hooks import register_feature_hooks, remove_feature_hooks
from utils.visualize import plot_feature_map


@CALLBACKS.register("feature_map")
class FeatureMapCallback(Callback):
    """
        在指定轮次采集并保存模型各层的特征图
    """

    def __init__(self, save_dir, interval, image_indices,
                 layers, max_channels, layer_names = None):

        self.save_dir = Path(save_dir)
        self.interval = interval
        self.image_indices = image_indices
        self.layers = layers
        self.layer_names = layer_names
        self.max_channels = max_channels
        self.images = {}

    def on_train_begin(self, trainer):
        """
            固定选取验证集图片，后续每轮复用同一份输入
        """
        self.images = {}
        if self.interval <= 0 or not self.image_indices:
            return

        if trainer.val_loader is None:
            raise ValueError("采集特征图需要提供验证集")
        if self.max_channels is not None and self.max_channels <= 0:
            raise ValueError("max_channels 必须为正整数或 null")

        dataset = trainer.val_loader.dataset
        for index in self.image_indices:
            if not 0 <= index < len(dataset):
                raise IndexError(f"图片索引 {index} 超出验证集范围，验证集共 {len(dataset)} 张图片")

            image, _ = dataset[index]
            self.images[index] = image.detach().cpu()

    @torch.inference_mode()
    def on_epoch_end(self, trainer):
        """
            按指定轮次执行一次额外的前向计算，采集结束后移除钩子
        """
        if not self.images or self.interval <= 0 or trainer.epoch % self.interval != 0:
            return

        model = trainer.task.model
        images = torch.stack(list(self.images.values())).to(trainer.device)

        # 单独记录每个模块的状态，保留被冻结的 BatchNorm 等层的评估模式
        states = {}
        for module in model.modules():
            states[module] = module.training

        hooks = self.register_hooks(model)
        try:
            model.eval()
            model(images)
        finally:
            remove_feature_hooks(hooks)
            for module, training in states.items():
                module.training = training

        self._save_features(hooks, trainer.epoch)

    def register_hooks(self, model):
        """
            根据配置选择需要采集的网络层
        """
        return register_feature_hooks(model, self.layers, self.layer_names)

    def _save_features(self, hooks, epoch):
        """
            按图片索引和轮次保存输入图及各层特征图，跳过全连接层等非空间输出
        """
        for position, (index, image) in enumerate(self.images.items()):
            directory = self.save_dir / f"image_{index}" / f"epoch_{epoch}"
            directory.mkdir(parents = True, exist_ok = True)
            save_image(image, directory / "original.png")

            for layer_index, (name, hook) in enumerate(hooks.items()):
                output = hook.output
                if output is None or output.ndim != 4:
                    continue

                save_path = directory / f"layer_{layer_index:02d}_{name}.png"
                plot_feature_map(output[position], save_path, self.max_channels)
