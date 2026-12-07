from torch import nn

#nn.module是所有神经网络的基础模型，为什么需要这个基类，里面包含了移动到cuda，模型各层的权重管理，模型保存，训练模式评测模式等接口
class MNISTModel(nn.Module):
    def __init__(self):
        super().__init__()
        #Sequential的参数 卷积输入通道个数（这里mnist只有一维），输出通道个数，卷积核大小 激活函数 将图片变成一维，线性层进行分类 这里卷积和线性层默认开启了偏置
        self.layers = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size = 3, padding = 1),
            nn.ReLU(), #池化和激活函数的顺序是可以颠倒的
            nn.MaxPool2d(2), #池化2d就是沿着2维的通道进行池化

            nn.Conv2d(16, 32, kernel_size= 3, padding = 1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 10)
        )

    def forward(self, x):
        return self.layers(x)