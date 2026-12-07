import math
import torch
from torch import nn
import torch.nn.functional as F

"""
 时间嵌入，这里的时间指的是步骤
"""
class TimeEmbedding(nn.Module):
    def __init__(self, embed_dim = 128, time_dim = 512):
        super().__init__()

        self.embed_dim = embed_dim

        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim)
        )

    def forward(self, t):
        half_dim = self.embed_dim // 2

        # 构造不同的频率，多个不同的维度描述时间，可以体现时间的变化，比如时间有时钟和分钟
        # 因为每个时间频率会产生一个sin和cos因此一半的就够了
        frequencies = torch.exp(
            -math.log(10000) * torch.arange(
                half_dim, device = t.device, dtype = torch.float32
            ) / (half_dim - 1)
        )

        # 时间步骤乘以生成的频率，None表示扩充维度
        angles = t.float()[:, None] * frequencies[None, :]

        # 变成完整的维度
        embedding = torch.cat(
            [angles.sin(), angles.cos()], dim = 1
        )

        # 学习如何使用这个时间嵌入
        return self.mlp(embedding)
"""
 ResidualBlock模块，前向卷积
"""
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_dim = 512, dropout = 0.1):
        super().__init__()

        # GroupNorm类似batchnorm，先分组然后计算均值和方差
        self.layers1 = nn.Sequential(
            nn.GroupNorm(32, in_channels),
            nn.SiLU(),
            nn.Conv2d(in_channels, out_channels, 3, padding = 1)
        )

        # 处理时间嵌入到合适维度
        self.time_projection = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_dim, out_channels)
        )

        self.layers2 = nn.Sequential(
            nn.GroupNorm(32, out_channels),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Conv2d(out_channels, out_channels, 3, padding = 1)
        )

        # 残差缩放到对应大小
        self.shortcut = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1)
        )

        # 第一次不更新，防止随机扰动了更新
        nn.init.zeros_(self.layers2[-1].weight)
        nn.init.zeros_(self.layers2[-1].bias)

    def forward(self, x, time_embedding):
        h = self.layers1(x)
        time = self.time_projection(time_embedding)

        # 将时间拉成相同维度
        h = h + time[:, :, None, None]

        h = self.layers2(h)
        return h + self.shortcut(x)

"""
 注意力模块，用于增强特征提取
"""
class AttentionBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()

        self.norm = nn.GroupNorm(32, channels)

        # 等价于直接线形层，但是不用变换通道
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.projection = nn.Conv2d(channels, channels, 1)

        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def forward(self, x):
        batch, channels, height, width = x.shape

        h = self.norm(x)
        q, k, v = self.qkv(h).chunk(3, dim = 1) # 生成q k v 并且赋值给对应的矩阵

        # 展开做点积
        q = q.flatten(2).transpose(1, 2)
        k = k.flatten(2)
        v = v.flatten(2).transpose(1, 2)

        scores = (q @ k) * (channels ** -0.5)
        attention = scores.softmax(dim = -1)

        h = attention @ v
        h = h.transpose(1, 2).reshape(batch, channels, height, width)

        return x + self.projection(h)

"""
 下采样
"""
class Downsample(nn.Module):
    def __init__(self, channels):
        super().__init__()

        self.conv = nn.Conv2d(channels, channels, 3, 2, 1)

    def forward(self, x):
        return self.conv(x)

"""
 上采样
"""
class Upsample(nn.Module):
    def __init__(self, channels):
        super().__init__()

        self.conv = nn.Conv2d(
            channels, channels, kernel_size = 3, padding = 1
        )
    def forward(self, x):
        # 插值
        x = F.interpolate(x, scale_factor = 2, mode = "nearest")

        return self.conv(x)

"""
 Unet
"""
class UNet(nn.Module):
    # 基础通道数设置为128维
    def __init__(self, in_channels = 3, base_channels = 128):
        super().__init__()

        time_dim = base_channels * 4

        self.time_embedding = TimeEmbedding(
            embed_dim = base_channels,
            time_dim = time_dim
        )

        """
        下采样（默认 base_channels=128）
        输入卷积 → [B, 128, 32, 32]
        残差块1   → [B, 128, 32, 32]
        残差块2   → [B, 128, 32, 32]
        下采样    → [B, 128, 16, 16]
        残差块1   → [B, 256, 16, 16]
        注意力1   → [B, 256, 16, 16]
        残差块2   → [B, 256, 16, 16]
        注意力2   → [B, 256, 16, 16]
        下采样    → [B, 256, 8, 8]
        残差块1   → [B, 256, 8, 8]
        残差块2   → [B, 256, 8, 8]
        下采样    → [B, 256, 4, 4]
        残差块1   → [B, 256, 4, 4]
        残差块2   → [B, 256, 4, 4]
        """
        self.input_conv = nn.Conv2d(
            in_channels, base_channels, kernel_size=3, padding=1
        )

        channel_mults = (1, 2, 2, 2)

        self.down_blocks = nn.ModuleList()

        current_channels = base_channels
        resolution = 32

        # 保存要拼接的特征维度
        self.skip_channels = [base_channels]

        for level, mult in enumerate(channel_mults):
            out_channels = base_channels * mult

            for _ in range(2):
                block = nn.ModuleDict({
                    "residual": 
                        ResidualBlock(
                        current_channels, out_channels, time_dim = time_dim, dropout = 0.1
                    ),
                    "attention": 
                        AttentionBlock(out_channels)
                        if resolution == 16
                        else nn.Identity()
                })

                self.down_blocks.append(block)

                current_channels = out_channels
                self.skip_channels.append(current_channels)

            # 最后一个阶段不下采样
            if level < len(channel_mults) - 1:
                self.down_blocks.append(
                    Downsample(current_channels)
                )
                self.skip_channels.append(current_channels)
                resolution //= 2

        """
        中间层
        残差块1 → [B, 256, 4, 4]
        注意力  → [B, 256, 4, 4]
        残差块2 → [B, 256, 4, 4]
        """
        self.middle_block1 = ResidualBlock(
            current_channels, current_channels, time_dim = time_dim, dropout = 0.1
        )

        self.middle_attention = AttentionBlock(current_channels)
        
        self.middle_block2 = ResidualBlock(
            current_channels, current_channels, time_dim = time_dim, dropout = 0.1
        )

        """
        上采样（每个残差块前拼接跳跃特征）
        残差块1   → [B, 256, 4, 4]
        残差块2   → [B, 256, 4, 4]
        残差块3   → [B, 256, 4, 4]
        上采样    → [B, 256, 8, 8]
        残差块1   → [B, 256, 8, 8]
        残差块2   → [B, 256, 8, 8]
        残差块3   → [B, 256, 8, 8]
        上采样    → [B, 256, 16, 16]
        残差块1   → [B, 256, 16, 16]
        注意力1   → [B, 256, 16, 16]
        残差块2   → [B, 256, 16, 16]
        注意力2   → [B, 256, 16, 16]
        残差块3   → [B, 256, 16, 16]
        注意力3   → [B, 256, 16, 16]
        上采样    → [B, 256, 32, 32]
        残差块1   → [B, 128, 32, 32]
        残差块2   → [B, 128, 32, 32]
        残差块3   → [B, 128, 32, 32]
        """
        self.up_blocks = nn.ModuleList()

        skip_channels = self.skip_channels.copy()

        for level in reversed(range(len(channel_mults))):
            out_channels = base_channels * channel_mults[level]

            for _ in range(3):
                skip_ch = skip_channels.pop()

                block = nn.ModuleDict({
                    "residual":
                        ResidualBlock(current_channels + skip_ch, out_channels, 
                                      time_dim = time_dim, dropout = 0.1),
                    "attention":
                        AttentionBlock(out_channels)
                        if resolution == 16
                        else nn.Identity()
                })

                self.up_blocks.append(block)
                current_channels = out_channels
                
            # 最后回到 32×32 后，不再上采样
            if level > 0:
                self.up_blocks.append(
                    Upsample(current_channels)
                )
                resolution *= 2

        """
        噪声预测层
        """
        self.output = nn.Sequential(
            nn.GroupNorm(32, current_channels),
            nn.SiLU(),
            nn.Conv2d(
                current_channels,
                in_channels,
                kernel_size = 3,
                padding = 1
            )
        )
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, x, t):
        time_embedding = self.time_embedding(t)

        h = self.input_conv(x)
        skips = [h]

        # 下采样
        for block in self.down_blocks:
            if isinstance(block, nn.ModuleDict):
                h = block["residual"](h, time_embedding)
                h = block["attention"](h)
            else:
                h = block(h)

            skips.append(h)

        # 中间层
        h = self.middle_block1(h, time_embedding)
        h = self.middle_attention(h)
        h = self.middle_block2(h, time_embedding)

        # 上采样路径
        for block in self.up_blocks:
            if isinstance(block, nn.ModuleDict):
                skip = skips.pop()
                h = torch.cat([h, skip], dim=1)

                h = block["residual"](h, time_embedding)
                h = block["attention"](h)
            else:
                h = block(h)

        # 输出预测噪声
        return self.output(h)

