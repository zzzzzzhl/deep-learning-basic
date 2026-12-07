import argparse
import math
from copy import deepcopy
from pathlib import Path

import torch
from torchvision.utils import save_image

if __package__:
    from .dataset import get_loader
    from .diffusion import GaussianDiffusion
    from .unet import UNet
else:
    from dataset import get_loader
    from diffusion import GaussianDiffusion
    from unet import UNet


def drop_text_condition(captions, probability):
    """每张图片独立决定是否使用空文本，图片本身不丢弃。"""
    drop_mask = torch.rand(len(captions)) < probability
    return ["" if drop else caption for caption, drop in zip(captions, drop_mask.tolist())]


@torch.no_grad()
def update_ema(ema_model, model, decay):
    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
        ema_param.mul_(decay).add_(param, alpha=1 - decay)
    for ema_buffer, buffer in zip(ema_model.buffers(), model.buffers()):
        ema_buffer.copy_(buffer)


@torch.no_grad()
def validate(model, diffusion, vae, text_encoder, loader, device):
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_images = 0
    try:
        for images, captions in loader:
            latents = vae.encode(images.to(device))
            context = text_encoder.encode(list(captions))
            loss = diffusion.training_loss(model, latents, context)
            total_loss += loss.item() * images.size(0)
            total_images += images.size(0)
    finally:
        model.train(was_training)
    # 随机采样时间步和噪声，验证损失会有一定波动。
    return total_loss / total_images


def train(args):
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else
                              "mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"训练设备：{device}", flush=True)

    # 先检查全量数据是否齐全，再下载、加载预训练模型。
    train_loader = get_loader(args.batch_size, train=True, num_workers=args.num_workers,
                              data_dir=args.data_dir, annotation_dir=args.annotation_dir)
    val_loader = get_loader(args.batch_size, train=False, num_workers=args.num_workers,
                            data_dir=args.data_dir, annotation_dir=args.annotation_dir)
    if __package__:
        from .vae import VAE
        from .text_encoder import TextEncoder
    else:
        from vae import VAE
        from text_encoder import TextEncoder
    vae = VAE().to(device).eval()
    text_encoder = TextEncoder().to(device).eval()
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    model = UNet().to(device)
    diffusion = GaussianDiffusion().to(device)
    ema_model = deepcopy(model).eval()
    ema_model.requires_grad_(False)

    # 只有 U-Net 参与优化。
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    start_epoch = 0
    global_step = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model"])
        ema_model.load_state_dict(checkpoint["ema_model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = checkpoint["epoch"]
        global_step = checkpoint["global_step"]
        # 恢复原训练的学习率和 EMA 配置；epochs 指目标总轮数。
        for name in ("lr", "warmup_steps", "ema_decay"):
            setattr(args, name, checkpoint["config"][name])
        del checkpoint
        print(f"从第 {start_epoch + 1} 轮继续，已更新 {global_step} 次", flush=True)

    save_dir = Path(__file__).parent / "checkpoints"
    sample_dir = Path(__file__).parent / "samples"
    save_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)
    prompts = ["A cat sitting on a sofa.", "A dog running on grass.",
               "A red car on a street.", "A boat on the water."]
    (sample_dir / "prompts.txt").write_text("\n".join(prompts), encoding="utf-8")
    sample_context = text_encoder.encode(prompts)
    unconditional_context = text_encoder.encode([""])
    print(f"文本丢弃概率：{args.condition_dropout:.0%}，预览 CFG：{args.guidance_scale:g}", flush=True)

    for epoch in range(start_epoch, args.epochs):
        model.train()
        total_loss = 0.0
        total_images = 0
        for batch_index, (images, captions) in enumerate(train_loader):
            images = images.to(device)
            latents = vae.encode(images)
            captions = drop_text_condition(list(captions), args.condition_dropout)
            context = text_encoder.encode(captions)
            scale = min((global_step + 1) / max(args.warmup_steps, 1), 1.0)
            for group in optimizer.param_groups:
                group["lr"] = args.lr * scale
            optimizer.zero_grad(set_to_none=True)
            loss = diffusion.training_loss(model, latents, context)
            if not torch.isfinite(loss):
                raise RuntimeError(f"第 {global_step} 步出现非有限损失")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            update_ema(ema_model, model, args.ema_decay)
            global_step += 1
            total_loss += loss.item() * images.size(0)
            total_images += images.size(0)
            if (batch_index + 1) % args.log_every == 0:
                print(f"第 {epoch + 1}/{args.epochs} 轮，批次 {batch_index + 1}/{len(train_loader)}，"
                      f"损失 {total_loss / total_images:.6f}，lr {optimizer.param_groups[0]['lr']:.2e}", flush=True)

        print(f"第 {epoch + 1} 轮，平均训练损失：{total_loss / total_images:.6f}", flush=True)
        # 先保存训练状态，验证或生成中断也不会丢失本轮训练。
        temporary_path = save_dir / "latest.tmp"
        torch.save({"epoch": epoch + 1, "global_step": global_step,
                    "model": model.state_dict(), "ema_model": ema_model.state_dict(),
                    "optimizer": optimizer.state_dict(), "config": vars(args)}, temporary_path)
        temporary_path.replace(save_dir / "latest.pth")

        if (epoch + 1) % args.val_every == 0 or epoch + 1 == args.epochs:
            val_loss = validate(ema_model, diffusion, vae, text_encoder, val_loader, device)
            print(f"EMA 验证噪声预测损失：{val_loss:.6f}", flush=True)

        if epoch == 0 or (epoch + 1) % args.sample_every == 0 or epoch + 1 == args.epochs:
            print("正在用固定文本和噪声生成图片（1000 步）……", flush=True)
            # 相同文本和随机种子，分别保存无增强基线及 CFG，方便公平比较。
            for guidance_scale in dict.fromkeys([1.0, args.guidance_scale]):
                generated = []
                for index in range(len(prompts)):
                    latents = diffusion.sample(
                        ema_model, sample_context[index:index + 1], seed=42 + index,
                        unconditional_context=unconditional_context,
                        guidance_scale=guidance_scale,
                    )
                    generated.append(vae.decode(latents).cpu())
                suffix = "" if guidance_scale == 1.0 else f"_cfg_{guidance_scale:g}"
                image_path = sample_dir / f"epoch_{epoch + 1:04d}{suffix}.png"
                save_image((torch.cat(generated) + 1) / 2, image_path, nrow=2)
                print(f"图片已保存：{image_path}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description="训练文本条件潜空间扩散模型")
    parser.add_argument("--epochs", type=int, default=100, help="目标总轮数（包含续训前已完成的轮数）")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--ema-decay", type=float, default=0.9999)
    parser.add_argument("--condition-dropout", type=float, default=0.1, help="训练时将描述替换为空文本的概率")
    parser.add_argument("--guidance-scale", type=float, default=3.0, help="生成预览时的 CFG 强度，同时保留 scale=1 基线")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--data-dir", default=None, help="包含 train2017、val2017 的解压目录")
    parser.add_argument("--annotation-dir", default=None, help="包含 captions JSON 的目录")
    parser.add_argument("--sample-every", type=int, default=5)
    parser.add_argument("--val-every", type=int, default=5)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    args = parser.parse_args()
    for name in ("epochs", "batch_size", "sample_every", "val_every", "log_every"):
        if getattr(args, name) <= 0:
            parser.error(f"{name} 必须大于 0")
    if args.lr <= 0 or args.warmup_steps < 0 or args.num_workers < 0 or not 0 <= args.ema_decay < 1:
        parser.error("请检查学习率、warmup、worker 数量和 EMA 系数")
    if not 0 <= args.condition_dropout <= 1 or not math.isfinite(args.guidance_scale) or args.guidance_scale < 0:
        parser.error("文本丢弃概率必须在 [0, 1]，CFG 强度必须为非负有限数")
    return args


if __name__ == "__main__":
    train(parse_args())
