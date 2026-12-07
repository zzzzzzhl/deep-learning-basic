import torch
from torch import nn

"""
 潜空间高斯扩散：输入是 VAE 缩放后的潜变量，输出也为潜变量
"""
class GaussianDiffusion(nn.Module):
    def __init__(self, timesteps = 1000):
        super().__init__()

        self.timesteps = timesteps

        # 每一步加入的噪声方差，linspace生成一组等差数列
        betas = torch.linspace(0.0001, 0.02, timesteps)
        alphas = 1.0 - betas
        
        # 一步到xt的系数 cumprod是连乘
        alpha_bars = torch.cumprod(alphas, dim = 0)

        # 保存为 buffer：不参与训练，这是nn.Module的方法
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bars", alpha_bars)

    def q_sample(self, x_start, t, noise = None):
        if noise is None:
            noise = torch.randn_like(x_start) # 没给噪声就随机生成

        alpha_bar = self.alpha_bars[t][:, None, None, None]
        x_t = alpha_bar.sqrt() * x_start + (1.0 - alpha_bar).sqrt() * noise

        return x_t, noise

    """
     训练损失
    """
    def training_loss(self, model, x_start, context):
        batch_size = x_start.size(0)

        # 每张图片随机选择一个时间步
        t = torch.randint(
            0,
            self.timesteps,
            (batch_size,),
            device=x_start.device,
        )

        # 加噪，并保留真实噪声
        x_t, noise = self.q_sample(x_start, t)

        # 模型预测噪声
        predicted_noise = model(x_t, t, context)

        # 预测噪声与真实噪声之间的均方误差
        loss = (predicted_noise - noise).square().mean()

        return loss

    """
     推理阶段
    """
    @torch.no_grad()
    def p_sample(self, model, x_t, t, context, generator=None,
                 unconditional_context=None, guidance_scale=1.0):
        predicted_noise = model(x_t, t, context)
        if guidance_scale != 1.0:
            if unconditional_context is None:
                raise ValueError("CFG 需要空文本编码 unconditional_context")
            # 空文本也必须经过 CLIP 编码，不能直接用全零张量代替。
            unconditional_noise = model(x_t, t, unconditional_context)
            predicted_noise = unconditional_noise + guidance_scale * (
                predicted_noise - unconditional_noise
            )

        beta = self.betas[t][:, None, None, None]
        alpha = self.alphas[t][:, None, None, None]
        alpha_bar = self.alpha_bars[t][:, None, None, None]

        # 前一步的累计系数；第一个时间步之前为 1
        previous_t = (t - 1).clamp(min=0)
        previous_alpha_bar = torch.where(
            t == 0,
            torch.ones_like(t, dtype=x_t.dtype),
            self.alpha_bars[previous_t],
        )[:, None, None, None]

        # 根据预测噪声估计干净潜变量；潜变量不限制在 [-1, 1]
        predicted_start = (
            x_t - (1 - alpha_bar).sqrt() * predicted_noise
        ) / alpha_bar.sqrt()

        # 计算反向分布的均值
        mean = (
            previous_alpha_bar.sqrt() * beta
            / (1 - alpha_bar) * predicted_start
            + alpha.sqrt() * (1 - previous_alpha_bar)
            / (1 - alpha_bar) * x_t
        )

        if generator is None:
            noise = torch.randn_like(x_t)
        else:
            # 使用独立的 CPU 随机数生成器，兼容 CPU、CUDA 和 MPS
            noise = torch.randn(
                x_t.shape, generator=generator, dtype=x_t.dtype
            ).to(x_t.device)

        # 最后一步只输出均值，不再加入随机噪声
        mask = (t > 0)[:, None, None, None]

        return mean + mask * beta.sqrt() * noise

    @torch.no_grad()
    def sample(self, model, context, latent_size=32, seed=42,
               unconditional_context=None, guidance_scale=1.0):
        device = self.betas.device
        context = context.to(device)
        if unconditional_context is not None:
            unconditional_context = unconditional_context.to(device)
            if unconditional_context.shape != context.shape:
                raise ValueError("空文本和条件文本编码必须形状相同")
        if guidance_scale != 1.0 and unconditional_context is None:
            raise ValueError("CFG 需要空文本编码 unconditional_context")
        batch_size = context.size(0)
        # 固定整个采样过程的随机数，不影响训练使用的随机数
        generator = torch.Generator(device="cpu").manual_seed(seed)
        was_training = model.training
        model.eval()

        try:
            x = torch.randn(
                batch_size, 4, latent_size, latent_size,
                generator=generator,
            ).to(device)

            for step in reversed(range(self.timesteps)):
                t = torch.full(
                    (batch_size,), step, device=device, dtype=torch.long
                )
                x = self.p_sample(
                    model, x, t, context, generator=generator,
                    unconditional_context=unconditional_context,
                    guidance_scale=guidance_scale,
                )

            # 由外部调用 vae.decode(x)，恢复成图片
            return x
        finally:
            model.train(was_training)
