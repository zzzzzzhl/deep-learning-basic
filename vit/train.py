from dataset import get_train_val_loaders
from model import ViT
from pathlib import Path
from torch import nn
import torch
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--resume", type = str, default = None)
parser.add_argument("--epochs", type = int, default = 100)
parser.add_argument("--start-epoch", type = int, default = 0)
parser.add_argument("--lr", type = float, default = None)
args = parser.parse_args()


model = ViT()
if args.resume:
    model.load_state_dict(
        torch.load(args.resume, map_location="cpu", weights_only=True)
    )
model_dir = Path(__file__).parent / "model"
model_dir.mkdir(exist_ok = True)

epoches = args.epochs
lr = args.lr if args.lr is not None else (
    1e-4 if args.resume else 3e-4
)
train_loader, val_loader = get_train_val_loaders(batch_size=128)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr = lr,
    weight_decay = 0.05
)
"""
调度器可以调整学习率
"""
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max = epoches
)

def validate():
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            output = model(images)
            loss = criterion(output, labels)

            total_loss += loss.item() * labels.size(0)
            correct += (output.argmax(dim = 1) == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total

def train():
    model.train()

    for epoch in range(epoches):
        current_epoch = args.start_epoch + epoch + 1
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

        print(f"第 {current_epoch} 轮，损失：{total_loss / total:.4f}，训练准确率：{correct / total:.2%}")
       
        if current_epoch % 5 == 0:
            model.eval()
            val_loss, val_accuracy = validate()
            print(f"验证损失：{val_loss:.4f}，验证准确率：{val_accuracy:.2%}")
            torch.save(model.state_dict(), model_dir / f"vit{current_epoch}.pth")
            model.train()

       
        scheduler.step()


if __name__ == "__main__":
  
    train()
    torch.save(model.state_dict(), model_dir / "vit.pth")
