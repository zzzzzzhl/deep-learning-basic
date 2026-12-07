from torch import nn

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride = 1): #输入通道数和卷积的输入类似
        super().__init__()

        self.layers = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels, 
                kernel_size = 3, stride = stride, padding = 1, bias = False), # 之后有batchnorm因此偏置可以不需要
            nn.BatchNorm2d(out_channels), # 每一个通道做自己的batchnorm
            nn.ReLU(),
            nn.Conv2d(
                out_channels, out_channels, 
                kernel_size = 3, padding = 1, bias = False),
            nn.BatchNorm2d(out_channels),
        )

        if in_channels != out_channels or stride != 1:
            self.short_cut = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels,
                    kernel_size = 1, stride = stride, bias = False
                ),
                nn.BatchNorm2d(out_channels)
            )
        else: 
            self.short_cut = nn.Identity()

        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.layers(x)
        out = out + self.short_cut(x)
        return self.relu(out)

class ResNet(nn.Module):
    def __init__(self):
        super().__init__()

        # 第一次输入的卷积
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size = 3, padding = 1, bias = False),
            nn.BatchNorm2d(16),
            nn.ReLU()
        )

        # 每层两个块
        self.stage1 = nn.Sequential(
            ResidualBlock(16, 16),
            ResidualBlock(16, 16)
        )

        self.stage2 = nn.Sequential(
            ResidualBlock(16, 32, stride = 2),
            ResidualBlock(32, 32)
        )

        self.stage3 = nn.Sequential(
            ResidualBlock(32, 64, stride = 2),
            ResidualBlock(64, 64)
        )

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(64, 10)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.pool(x)
        x = self.flatten(x)
        return self.fc(x)
