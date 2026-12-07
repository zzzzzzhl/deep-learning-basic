from pathlib import Path
import torch
from torch.utils.data import TensorDataset, DataLoader, Dataset, Subset
from torchvision import transforms
import pickle


class CIFAR100Dataset(Dataset):
    def __init__(self, train = True, augment = None):
        super().__init__()
        data_dir = Path(__file__).parent / "data" / "cifar-100-python"

        filename = "train" if train else "test"

        with open(data_dir / filename, "rb") as f:
            batch = pickle.load(f, encoding="bytes")

        # 保留 uint8，取单张图片时再转换
        self.images = batch[b"data"].reshape(-1, 3, 32, 32)
        self.labels = batch[b"fine_labels"]

        if augment is None:
            augment = train

        
        operations = [transforms.ToPILImage()] # 转换成RGB图像

        if augment:
            # 添加随机噪声， 50%概率反转和添加黑边
            operations +=[
                transforms.RandomCrop(32, padding = 4),
                transforms.RandomHorizontalFlip(p = 0.5),
            ]
            
        operations += [
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.5071, 0.4867, 0.4408),
                std=(0.2675, 0.2565, 0.2761)
            )
        ]

        self.transform = transforms.Compose(operations)

    def __len__(self):
            return len(self.labels)

    def __getitem__(self, index):
            image = self.images[index].transpose(1, 2, 0)
            image = self.transform(image)
            label = torch.tensor(self.labels[index], dtype = torch.long)
            return image, label

def get_loader(train = True, batch_size = 128):
    
    dataset = CIFAR100Dataset(train = train)

    return DataLoader(dataset, batch_size = batch_size, shuffle = train)

def get_train_val_loaders(batch_size = 128):
    # 同一份原始训练数据，分别使用不同处理方式
    train_data = CIFAR100Dataset(train=True, augment=True)
    val_data = CIFAR100Dataset(train=True, augment=False)

    # 固定随机种子，使每次划分一致
    generator = torch.Generator().manual_seed(42)
    indices = torch.randperm(len(train_data), generator=generator)

    val_indices = indices[:5000].tolist()
    train_indices = indices[5000:].tolist()

    train_loader = DataLoader(
        Subset(train_data, train_indices),
        batch_size=batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        Subset(val_data, val_indices),
        batch_size=batch_size,
        shuffle=False
    )

    return train_loader, val_loader