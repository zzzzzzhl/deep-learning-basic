import torch
from torch import nn

"""
# 多头注意力机制
 简单理解多头注意力机制，比如一个人的属性由身高和体重构成，
 多头将这两个属性拆分成身高和体重进行注意力，单头则一个人作为一个整体
 多头在最后将各个属性再拼接成为一个人
"""
class MultiHeadSelfAttention(nn.Module):
    def __init__(self, embed_dim = 128, num_heads = 4, dropout = 0.1):
        super().__init__()

        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim要能倍num_heads整除")

        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        # QKV是三个独立的矩阵，因此可以并行
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)

        self.attention_dropout = nn.Dropout(dropout)
        # 映射层，将拼接后的信息融合
        self.projection = nn.Linear(embed_dim, embed_dim)
        self.output_dropout = nn.Dropout(dropout)

    def forward(self, x):
        batch_size, num_tokens, embed_dim = x.shape

        qkv = self.qkv(x) # 计算得到QKV
        # 划分成多头注意力
        qkv = qkv.reshape(
            batch_size, num_tokens, 3, self.num_heads, self.head_dim
        )
        qkv = qkv.permute(2, 0, 3, 1, 4) # 变成qkv，batch，head, tokens, head_dim，便于拆分
        q, k, v = qkv.unbind(dim = 0) # 按第一个维度拆分成qkv

        # 计算相关性的权重，transpose是交换最后两个维度，这里作为转置
        scores = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)

        attention = torch.softmax(scores, dim = -1)
        attention = self.attention_dropout(attention)

        out = attention @ v # 得到权重后获取真正的value值

        out = out.transpose(1, 2).reshape(
            batch_size, num_tokens, embed_dim
        )

        out = self.projection(out) # 融合多头注意力部分
        return self.output_dropout(out)
    
"""
# 嵌入模块，先把图片转变成类似词嵌入
"""
class PatchEmbedding(nn.Module):
    def __init__(self, in_channels = 3, patch_size = 4, embed_dim = 128):
        super().__init__()

        self.projection = nn.Conv2d(
            in_channels = in_channels,
            out_channels = embed_dim,
            kernel_size = patch_size,
            stride = patch_size
        )

    def forward(self, x):
        x = self.projection(x)
        x = x.flatten(2) # 从第二个维度开始把后面的维度合并
        x = x.transpose(1, 2) # 变成batch数，一个图片多少块，一块多少维向量
        return x

"""
 transformer由一个个transformerBlock块构成，一个block包含一个多头和一个mlp层
"""
class TransformerBlock(nn.Module):
    def __init__(self, embed_dim = 128, num_heads = 4, mlp_ratio = 4, dropout = 0.1):
        super().__init__()

        self.norm1 = nn.LayerNorm(embed_dim) # layernorm的作用和batchnorm类似，使数值平稳
        # transformer块由多头注意力构成
        self.attention = MultiHeadSelfAttention(
            embed_dim = embed_dim,
            num_heads = num_heads,
            dropout = dropout
        )

        self.norm2 = nn.LayerNorm(embed_dim)
        # 先扩展维度，学习更多的特征，然后再缩小和残缺相加
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * mlp_ratio),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * mlp_ratio, embed_dim),
            nn.Dropout(dropout)
        )
    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

"""
 将block组成完整的vit
"""
class ViT(nn.Module):
    def __init__(self, 
        image_size = 32,
        patch_size = 4,
        embed_dim = 128,
        nums_heads = 4,
        depth = 4,
        nums_class = 100,
        dropout = 0.1             
    ):
        super().__init__()

        if image_size % patch_size != 0:
            raise ValueError("image_size要被patch能整除")

        self.image_size = image_size
        num_patches = (image_size // patch_size) ** 2

        # 将图片变为向量
        self.patch_embedding = PatchEmbedding(
            in_channels = 3,
            patch_size = patch_size,
            embed_dim = embed_dim
        )

        # 分类任务需要一个类别输出,直接放在向量的最前面
        # 相当于存在一个类别的value空间，要把其拉向真实标签，而所有的图片特征共同决定怎么拉
        self.cls_token = nn.Parameter(
            torch.zeros(1, 1, embed_dim)
        )

        # 原本的文本有单词在句子有位置关系，图片也同步加上
        self.position_embedding = nn.Parameter(
            torch.zeros(1, num_patches + 1, embed_dim)
        )

        self.dropout = nn.Dropout(dropout)

        # 深度多深就创建多深，*表示解包
        self.blocks = nn.Sequential(*[
            TransformerBlock(
                embed_dim = embed_dim,
                num_heads = nums_heads,
                dropout = dropout
            )
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, nums_class) # cls维度变成类别维度

        # 随机初始化参数
        nn.init.trunc_normal_(self.cls_token, std = 0.02)
        nn.init.trunc_normal_(self.position_embedding, std = 0.02)

    def forward(self, x):
        batch_size = x.size(0)
        x = self.patch_embedding(x)

        # 拼接类别向量
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat((cls_tokens, x), dim = 1)

        # 位置信息的值加上去
        x = self.dropout(x + self.position_embedding)

        x = self.blocks(x)
        x = self.norm(x)

        return self.head(x[:, 0])