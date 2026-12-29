import torch
from torch import nn


class NoiseScheduler(nn.Module):
    """
        @param timesteps 扩散总步数
        @param beta_start 初始噪声方差
        @param beta_end 最终噪声方差
    """

    def __init__(self, timesteps, beta_start, beta_end):
        super().__init__()

        self.timesteps = timesteps

        betas = torch.linspace(beta_start, beta_end, timesteps)
        alphas = 1 - betas
        alphas_cumprod = torch.cumprod(alphas, dim = 0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)

        alphas_cumprod_prev = torch.cat([torch.ones(1), alphas_cumprod[:-1]])
        variance = betas * (1 - alphas_cumprod_prev) / (1 - alphas_cumprod)
        self.register_buffer("variance", variance)

    def add_noise(self, x, noise, t):
        """
            @param x 原始图片
            @param noise 标准高斯噪声
            @param t 每个样本对应的时间步
        """

        alpha = self.alphas_cumprod[t]
        alpha = alpha.reshape(-1, 1, 1, 1)

        x_t = torch.sqrt(alpha) * x + torch.sqrt(1 - alpha) * noise

        return x_t

    def predict_original(self, x_t, pred_noise, t):
        """用预测噪声从当前时间步直接估计原图，不经过反向采样。"""
        alpha = self.alphas_cumprod[t].reshape(-1, 1, 1, 1)
        return (x_t - torch.sqrt(1 - alpha) * pred_noise) / torch.sqrt(alpha)

    def step(self, x_t, pred_noise, t):
        """
            @param x_t 当前带噪图片
            @param pred_noise 模型预测的噪声
            @param t 当前时间步
        """
        beta = self.betas[t].reshape(-1, 1, 1, 1)
        alpha = self.alphas[t].reshape(-1, 1, 1, 1)
        alpha_bar = self.alphas_cumprod[t].reshape(-1, 1, 1, 1)
        variance = self.variance[t].reshape(-1, 1, 1, 1)

        # 计算反向分布的均值
        mean = (x_t - beta / torch.sqrt(1 - alpha_bar) * pred_noise)
        mean = mean / torch.sqrt(alpha)

        # 随机采样
        noise = torch.randn_like(x_t)
        x_prev = mean + torch.sqrt(variance) * noise

        return x_prev
