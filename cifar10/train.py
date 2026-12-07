import torch
from torch import nn
from pathlib import Path
from dataset import get_loader
from model import ResNet


model_dir = Path(__file__).parent / "model"
model_dir.mkdir(exist_ok = True)
train_loader = get_loader(train = True, batch_size = 64)

model = ResNet()

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr = 0.001)

def train():
    model.train()

    for epoch in range(15):
        total_loss = 0
        correct = 0
        total = 0

        for images, labels in train_loader:
            optimizer.zero_grad()

            output = model(images)
            loss = criterion(output, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0) # 交叉熵损失会计算一个batch的平均损失因此这里计算总损失
            correct += (output.argmax(dim = 1) == labels).sum().item()
            total += labels.size(0)

        print(f"第 {epoch + 1} 轮，" f"损失：{total_loss / total:.4f}" f"训练准确率{correct / total : .2%}") 

if __name__ == "__main__":
    train()
    torch.save(model.state_dict(), model_dir / "resnet.pth")