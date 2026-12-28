import torch

from core import TASKS
from ..supervised import SupervisedTask
from .noise_scheduler import NoiseScheduler


"""
—————————————————————————————————————————— 扩散模型任务 ——————————————————————————————————————————
"""

@TASKS.register("DiffusionTask")
class DiffusionTask(SupervisedTask):
    default_config = {
        "noise_scheduler" : {
            "timesteps" : 1000,
            "beta_start" : 0.0001,
            "beta_end" : 0.02
        },
        "loss" : {
            "type" : "MSELoss"
        }
    }

    def __init__(self, model, noise_scheduler, **kwargs):
        super().__init__(model, **kwargs)
        self.noise_scheduler = noise_scheduler

    @classmethod
    def _build_params(cls, config):
        params = super()._build_params(config)
        params["noise_scheduler"] = NoiseScheduler(
            **config["noise_scheduler"]
        )
        return params

    def forward(self, x, t):
        return self.model(x, t)

    def _prepare_batch(self, batch):
        """
            随机生成时间步和噪声，构建带噪样本
        """
        images, _ = self.unpack_batch(batch)

        t = torch.randint(0, self.noise_scheduler.timesteps, (images.size(0),), device = images.device)
        noise = torch.randn_like(images)
        x_t = self.noise_scheduler.add_noise(images, noise, t)

        return x_t, t, noise

    def forward_batch(self, batch):
        x_t, t, _ = batch
        return self(x_t, t)

    def _shared_step(self, batch):
        batch = self._prepare_batch(batch)
        return super()._shared_step(batch)

    def hook_step(self, batch):
        batch = self._prepare_batch(batch)
        super().hook_step(batch)

    @torch.no_grad()
    def sample(self, shape):
        """
            @param shape 生成数据的维度，例如 [16, 1, 28, 28]
        """
        device = next(self.model.parameters()).device

        # 初始化纯高斯噪声
        x = torch.randn(shape, device = device)

        with self.evaluation_mode():
            # 逐步反向去噪
            for i in reversed(range(self.noise_scheduler.timesteps)):
                t = torch.full(
                    (shape[0],), i,
                    device = device, dtype = torch.long
                )

                pred_noise = self(x, t)
                x = self.noise_scheduler.step(x, pred_noise, t)

        return x
