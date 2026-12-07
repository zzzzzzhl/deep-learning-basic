import math
import torch
from torch import nn
import torch.nn.functional as F

"""
 复用 DDPM 的 UNet 骨架，使用完整 SpatialTransformer 融合文本条件
"""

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

        # 初始残差分支输出为零，最后一个卷积仍能接收梯度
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

class CrossAttention(nn.Module):
    """序列的多头注意力；context 为空时就是自注意力。"""
    def __init__(self, query_dim, context_dim=None, num_heads=8, dropout=0.0):
        super().__init__()
        if query_dim % num_heads != 0:
            raise ValueError("query_dim 必须能被 num_heads 整除")
        context_dim = query_dim if context_dim is None else context_dim
        self.num_heads = num_heads
        self.head_dim = query_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.to_q = nn.Linear(query_dim, query_dim, bias=False)
        self.to_k = nn.Linear(context_dim, query_dim, bias=False)
        self.to_v = nn.Linear(context_dim, query_dim, bias=False)
        self.projection = nn.Sequential(
            nn.Linear(query_dim, query_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x, context=None):
        context = x if context is None else context
        batch, length, channels = x.shape
        q = self.to_q(x)
        k = self.to_k(context)
        v = self.to_v(context)

        q = q.reshape(batch, -1, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(batch, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(batch, -1, self.num_heads, self.head_dim).transpose(1, 2)

        attention = ((q @ k.transpose(-2, -1)) * self.scale).softmax(dim=-1)
        h = (attention @ v).transpose(1, 2).reshape(batch, length, channels)
        return self.projection(h)


class GEGLU(nn.Module):
    """将线性层输出分为特征和门控两部分。"""
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.projection = nn.Linear(dim, hidden_dim * 2)

    def forward(self, x):
        features, gate = self.projection(x).chunk(2, dim=-1)
        return features * F.gelu(gate)


class FeedForward(nn.Module):
    def __init__(self, dim, mult=4, dropout=0.0):
        super().__init__()
        hidden_dim = dim * mult
        self.layers = nn.Sequential(
            GEGLU(dim, hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
        )

    def forward(self, x):
        return self.layers(x)


class BasicTransformerBlock(nn.Module):
    """自注意力 → 交叉注意力 → GEGLU 前馈网络。"""
    def __init__(self, dim, context_dim=768, num_heads=8, dropout=0.0):
        super().__init__()
        self.self_attention = CrossAttention(dim, num_heads=num_heads, dropout=dropout)
        self.cross_attention = CrossAttention(dim, context_dim, num_heads, dropout)
        self.feed_forward = FeedForward(dim, dropout=dropout)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)

    def forward(self, x, context):
        x = x + self.self_attention(self.norm1(x))
        x = x + self.cross_attention(self.norm2(x), context)
        x = x + self.feed_forward(self.norm3(x))
        return x


class SpatialTransformer(nn.Module):
    """将图像特征转换为序列，经过完整 Transformer 后恢复空间排列。"""
    def __init__(self, channels, context_dim=768, num_heads=8, depth=1, dropout=0.0):
        super().__init__()
        self.norm = nn.GroupNorm(32, channels, eps=1e-6)
        self.input_projection = nn.Conv2d(channels, channels, 1)
        self.blocks = nn.ModuleList([
            BasicTransformerBlock(channels, context_dim, num_heads, dropout)
            for _ in range(depth)
        ])
        self.output_projection = nn.Conv2d(channels, channels, 1)
        # 初始时整个 SpatialTransformer 是恒等映射，之后逐步学习残差。
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    def forward(self, x, context):
        batch, channels, height, width = x.shape
        h = self.input_projection(self.norm(x))
        h = h.flatten(2).transpose(1, 2)
        for block in self.blocks:
            h = block(h, context)
        h = h.transpose(1, 2).reshape(batch, channels, height, width)
        return x + self.output_projection(h)

"""
 UNet网络
"""
class UNet(nn.Module):
    def __init__(self, base_channels=128, context_dim=768,
                 channel_mults=(1, 2, 4, 4)):
        super().__init__()

        time_dim = base_channels * 4

        self.time_embedding = TimeEmbedding(base_channels, time_dim)

        # VAE 编码得到的潜变量是 4 通道
        self.input_conv = nn.Conv2d(4, base_channels, kernel_size=3, padding=1)


        # 默认四个阶段：[128, 256, 512, 512]，增强低分辨率特征的容量。
        # 旧版权重需显式使用 channel_mults=(1, 2, 2, 2) 构建模型。
        # 每个阶段仍包含两个残差块及对应的 SpatialTransformer。
        channels = base_channels

        self.down_blocks = nn.ModuleList()
        self.skip_channels = [channels]

        for level, mult in enumerate(channel_mults):
            out_channels = base_channels * mult

            for _ in range(2):
                self.down_blocks.append(nn.ModuleDict({
                    "residual": ResidualBlock(
                        channels, out_channels, time_dim
                    ),
                    "transformer": SpatialTransformer(out_channels, context_dim),
                }))

                channels = out_channels
                self.skip_channels.append(channels)

            if level < len(channel_mults) - 1:
                self.down_blocks.append(Downsample(channels))
                self.skip_channels.append(channels)


        # 中间层，添加了交叉注意力，融合文本信息
        self.middle_block1 = ResidualBlock(channels, channels, time_dim)
        self.middle_transformer = SpatialTransformer(channels, context_dim)
        self.middle_block2 = ResidualBlock(channels, channels, time_dim)

        # 上采样部分，新增了交叉注意力模块
        self.up_blocks = nn.ModuleList()
        skip_channels = self.skip_channels.copy()

        for level in reversed(range(len(channel_mults))):
            out_channels = base_channels * channel_mults[level]

            for _ in range(3):
                skip_ch = skip_channels.pop()

                self.up_blocks.append(nn.ModuleDict({
                    "residual": ResidualBlock(
                        channels + skip_ch,
                        out_channels,
                        time_dim,
                    ),
                    "transformer": SpatialTransformer(out_channels, context_dim),
                }))

                channels = out_channels

            if level > 0:
                self.up_blocks.append(Upsample(channels))

        # 输出层，输出4通道
        self.output = nn.Sequential(
            nn.GroupNorm(32, channels),
            nn.SiLU(),
            nn.Conv2d(channels, 4, kernel_size=3, padding=1),
        )

        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    # 训练时候多了一个context参数，表示文本的特征向量
    def forward(self, x, t, context):
        time_embedding = self.time_embedding(t)

        h = self.input_conv(x)
        skips = [h]

        # 下采样，并保存跳跃特征
        for block in self.down_blocks:
            if isinstance(block, nn.ModuleDict):
                h = block["residual"](h, time_embedding)
                h = block["transformer"](h, context)
            else:
                h = block(h)

            skips.append(h)

        # 中间层
        h = self.middle_block1(h, time_embedding)
        h = self.middle_transformer(h, context)
        h = self.middle_block2(h, time_embedding)

        # 上采样，拼接跳跃特征
        for block in self.up_blocks:
            if isinstance(block, nn.ModuleDict):
                h = torch.cat([h, skips.pop()], dim=1)
                h = block["residual"](h, time_embedding)
                h = block["transformer"](h, context)
            else:
                h = block(h)

        return self.output(h)
