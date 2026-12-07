import torch
from torch import nn
from diffusers import AutoencoderKL

"""
 VAE模型结构
"""
class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        
        """
         采用预训练的权重，从huggingface上下载
        """
        self.vae = AutoencoderKL.from_pretrained("CompVis/stable-diffusion-v1-4", subfolder="vae")

        self.vae.eval()
        self.vae.requires_grad_(False)

    """
     编码函数
    """
    @torch.no_grad()
    def encode(self, images):
        posterior = self.vae.encode(images).latent_dist
        latents = posterior.sample()

        # 缩放系数，简单理解为作用就是标准化，防止噪声无用
        return latents * self.vae.config.scaling_factor

    """
     解码函数
    """
    @torch.no_grad()
    def decode(self, latents):
        latents = latents / self.vae.config.scaling_factor
        images = self.vae.decode(latents).sample

        return images.clamp(-1, 1)