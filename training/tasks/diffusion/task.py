import torch

from core import SAMPLE_TRANSFORMS, TASKS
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

    def on_test_start(self):
        from engine.trackers import LossTracker

        self.test_losses = LossTracker()

    def test_step(self, batch):
        """沿用验证阶段的加噪和预测流程，按样本数累计噪声预测损失。"""
        loss = self.validation_step(batch)
        self.test_losses.update(self.loss_dict(loss), self.get_batch_size(batch))

    def on_test_end(self):
        return self.test_losses.compute()

    def prepare_hook_batch(self, batch):
        """未指定可视化变换时，沿用训练时的随机时间步和噪声。"""
        return self._prepare_batch(batch)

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


"""
—————————————————————————————————————————— 扩散样本变换 ——————————————————————————————————————————
"""

@SAMPLE_TRANSFORMS.register("diffusion_inputs")
def diffusion_inputs(task, batch, timesteps, noise_seeds):
    """
        每个种子生成一份标准高斯噪声，依次用不同时间步对原图加噪

        @param timesteps 可视化时间步，使用噪声调度器的下标
        @param noise_seeds 固定噪声种子，样本顺序和批次大小不影响噪声
    """
    images, _ = task.unpack_batch(batch)
    scheduler = task.noise_scheduler
    if not timesteps or not noise_seeds:
        raise ValueError("timesteps 和 noise_seeds 不能为空")
    if min(timesteps) < 0 or max(timesteps) >= scheduler.timesteps:
        raise ValueError(f"时间步应在 0 到 {scheduler.timesteps - 1} 之间")

    for seed in noise_seeds:
        generator = torch.Generator(device = "cpu").manual_seed(seed)
        noise = torch.randn(images.shape[1:], generator = generator, device = "cpu")
        noise = noise.to(images).expand_as(images)

        for step in timesteps:
            t = torch.full((len(images),), step, device = images.device, dtype = torch.long)
            x_t = scheduler.add_noise(images, noise, t)
            yield {"t": step, "seed": seed}, (x_t, t, noise)
