from pathlib import Path
from copy import deepcopy

import torch
from torchvision.utils import save_image

from model import UNet
from diffusion import GaussianDiffusion
from dataset import get_loader

def train():
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"训练设备{device}")

    model = UNet().to(device)
    diffusion = GaussianDiffusion().to(device)

    ema_model = deepcopy(model).eval()
    ema_model.requires_grad_(False)

    train_loader = get_loader(batch_size = 128)

    learning_rate = 2e-4
    warmup_steps = 5000
    ema_decay = 0.9999
    epochs = 100
    sample_every = 5  # 每隔多少轮保存一次生成图片
    sample_count = 16
    sample_seed = 42  # 各轮使用相同噪声，方便对比

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )
    save_dir = Path(__file__).parent / "checkpoints"
    save_dir.mkdir(parents=True, exist_ok=True)
    sample_dir = Path(__file__).parent / "samples"
    sample_dir.mkdir(parents=True, exist_ok=True)

    global_step = 0
    model.train()

    for epoch in range(epochs):
        total_loss = 0.0
        total_images = 0

        for images in train_loader:
            images = images.to(device)

            # 前 5000 次更新逐渐提高学习率
            scale = min((global_step + 1) / warmup_steps, 1.0)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate * scale

            optimizer.zero_grad(set_to_none=True)

            loss = diffusion.training_loss(model, images)
            loss.backward()

            # 限制梯度大小
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=1.0
            )

            optimizer.step()

            # 更新 EMA 参数
            with torch.no_grad():
                for ema_param, param in zip(
                    ema_model.parameters(), model.parameters()
                ):
                    ema_param.mul_(ema_decay).add_(
                        param, alpha=1 - ema_decay
                    )

            global_step += 1
            total_loss += loss.item() * images.size(0)
            total_images += images.size(0)

        print(
            f"第 {epoch + 1} 轮，"
            f"步数：{global_step}，"
            f"平均损失：{total_loss / total_images:.6f}"
        )

        torch.save(
            {
                "epoch": epoch + 1,
                "global_step": global_step,
                "model": model.state_dict(),
                "ema_model": ema_model.state_dict(),
                "optimizer": optimizer.state_dict(),
            },
            save_dir / "latest.pth",
        )

        # 保留不同训练阶段的图片，不覆盖以前的结果
        if epoch == 0 or (epoch + 1) % sample_every == 0 or epoch + 1 == epochs:
            print(f"第 {epoch + 1} 轮：正在使用 EMA 模型生成图片……", flush=True)
            generated = diffusion.sample(
                ema_model, batch_size=sample_count, seed=sample_seed
            )
            image_path = sample_dir / f"epoch_{epoch + 1:04d}.png"
            # [-1, 1] 转换为保存图片需要的 [0, 1]
            save_image(
                (generated.cpu() + 1) / 2,
                image_path,
                nrow=4,
            )
            print(f"生成图片已保存：{image_path}", flush=True)


if __name__ == "__main__":
    train()
