from pathlib import Path
import pickle
import numpy as np

from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

class CIFAR10Dataset(Dataset):
    def __init__(self):
        data_dir = Path(__file__).parent / "data" / "cifar-10-batches-py"

        images = []

        for i in range(1, 6):
            with open(data_dir / f"data_batch_{i}", "rb") as f:
                batch = pickle.load(f, encoding = "bytes")
            images.append(batch[b"data"])

        self.images = np.concatenate(images, axis = 0).reshape(-1, 3, 32, 32)

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomHorizontalFlip(p = 0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean = (0.5, 0.5, 0.5), std = (0.5, 0.5, 0.5))
        ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image = self.images[index].transpose(1, 2, 0)
        return self.transform(image)

def get_loader(batch_size=128):
    return DataLoader(
        CIFAR10Dataset(),
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
    )
