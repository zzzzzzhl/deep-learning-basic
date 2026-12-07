from pathlib import Path
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader

# 导入自己写的模型
from model import MNISTModel
from torch import nn
data_dir = Path(__file__).parent / "data"

# fromfile参数 图片文件路径 每个数占用字节数 跳过开头多少字节（这些是数据集固定的） 
images = np.fromfile(
    data_dir / "train-images.idx3-ubyte",
    dtype = np.uint8,
    offset = 16
).reshape(-1, 28, 28)

labels = np.fromfile(
    data_dir / "train-labels.idx1-ubyte",
    dtype = np.uint8,
    offset = 8
)

#将numpy的数据格式变成pytorch的格式
images = torch.from_numpy(images).float().unsqueeze(1) / 255.0
labels = torch.from_numpy(labels).long()

#数据和标签匹配成一对
dataset = TensorDataset(images, labels)

#数据加载器，加载到模型中
train_loader = DataLoader(
    dataset,
    batch_size = 64,
    shuffle = True
)

model = MNISTModel()
# 分类任务采用交叉熵损失
criterion = nn.CrossEntropyLoss()

# 创建优化器，用于更新模型的参数， 将模型参数先给到优化器使用，学习率设为0.001， adam和sgd的区别在于更新参数的算法不同
optimizer = torch.optim.Adam(model.parameters(), lr = 0.001)

model.train()

for epoch in range(5):
    total_loss = 0

    for batch_images, batch_labels in train_loader:
        optimizer.zero_grad() # 每一次的梯度都要清空
        output = model(batch_images) # 前向传播得到结果
        loss = criterion(output, batch_labels) # 计算损失
        loss.backward() # 计算梯度
        optimizer.step() # 更新参数

        total_loss += loss.item()

    print(f"第 {epoch + 1} 轮，平均损失为：{total_loss / len(train_loader): .4f}")#len(train_loader)是batch的个数

model_dir = Path(__file__).parent / "model"
model_dir.mkdir(exist_ok = True)
# 保存训练好的模型
torch.save(
    model.state_dict(),
    model_dir / "mnist_model.pth"
)
