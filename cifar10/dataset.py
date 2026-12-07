from pathlib import Path
import pickle
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader

def get_loader(train = True, batch_size = 64):
    data_dir = Path(__file__).parent / "data" / "cifar-10-batches-py"

    if train:
        filenames = [f"data_batch_{i}" for i in range(1, 6)]
    else:
        filenames = ["test_batch"]
    images = []
    labels = []

    for filename in filenames:
        with open(data_dir / filename, "rb") as f:
            batch = pickle.load(f, encoding = "bytes")

        images.append(batch[b"data"])
        labels.extend(batch[b"labels"])

    images = np.concatenate(images, axis = 0).reshape(-1, 3, 32, 32) # 将数据变成b，c，h，w的形式
    labels = np.array(labels, dtype = np.int64)

    images = torch.from_numpy(images).float() / 255.0
    labels = torch.from_numpy(labels).long()

    train_dataset = TensorDataset(images, labels)

    return DataLoader(
        train_dataset,
        batch_size = batch_size,
        shuffle = train
    )
