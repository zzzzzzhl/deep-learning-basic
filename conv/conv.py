import numpy as np
import torch
import torch.nn.functional as F

"模拟的输入数据，数据分别代表图片数量，图片维度，图片的宽高（分辨率）"
x = torch.rand(1, 3, 32, 32)


"卷积的输入, 卷积核的个数, 卷积核大小， 步长， 填充"
def conv2d(x, weight, stride = 1, padding = 0):
    batch_size, in_channels, h, w = x.shape
    out_channels, _, kernel_h, kernel_w = weight.shape
    "做填充，参数分别是上下左右填充的数目, 填充的值为0"
    x = F.pad(x, (padding, padding, padding, padding), value = 0)

    "计算输出的宽高，如何理解这个公式：原图加上padding后看能塞下多少个卷积核，+1前计算的是移动了多少步，每移动一步就能放一个卷积核，每放一个下一层就会多个数，最后补充起始位置"
    out_h = (h + 2 * padding - kernel_h) // stride + 1
    out_w = (w + 2 * padding - kernel_w) // stride + 1

    output = x.new_zeros((batch_size, out_channels, out_h, out_w))

    "卷积核的移动"
    for b in range(batch_size):
        for c in range(out_channels):
            for i in range(out_h):
                for j in range(out_w):
                    top = i * stride
                    left = j * stride

                    region = x[b, :, top:top + kernel_h, left:left + kernel_w]
                    output[b, c, i, j] = (region * weight[c]).sum() #python中sum中会把所有通道相加成为一个数

    return output

def test():
    "权重的输出宽度，输入宽度按还有，权重的大小"
    weight = torch.randn(8, 3, 3, 3)
    output = conv2d(x, weight)
    print(output.shape)

test()
