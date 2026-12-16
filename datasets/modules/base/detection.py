from core import get_defaults, builder
from .data_module import BaseDataModule


_defaults = get_defaults("detection_data")


class DetectionDataModule(BaseDataModule):
    """目标检测数据加载基类。"""

    dataset_class = None

    def __init__(self, data_dir, batch_size, num_workers,
                 train_transform=None, val_transform=None,
                 test_transform=None,
                 collate_fn=_defaults["collate_fn"],
                 test_split=_defaults["test_split"]):

        super().__init__(
            data_dir=data_dir,
            batch_size=batch_size,
            num_workers=num_workers,
            train_transform=builder.build_transform(train_transform),
            val_transform=builder.build_transform(val_transform),
            test_transform=builder.build_transform(test_transform),
            collate_fn=collate_fn
        )
        self.test_split = test_split

    def setup(self):
        
        self.train_dataset = self.dataset_class(
            self.data_dir,
            split="train",
            transform=self.train_transform
        )

        self.val_dataset = self.dataset_class(
            self.data_dir,
            split="val",
            transform=self.val_transform
        )

        # 使用相同的验证数据和预处理时，直接复用已有数据集
        if self.test_split == "val" and self.test_transform is None:
            self.test_dataset = self.val_dataset

    def test_dataloader(self):
        """
            独立评估时再加载指定的数据集，训练时无需准备测试集。
            未配置测试预处理时，沿用验证预处理。
        """
        if self.test_dataset is None:
            transform = self.test_transform
            if transform is None:
                transform = self.val_transform

            self.test_dataset = self.dataset_class(
                self.data_dir,
                split = self.test_split,
                transform = transform
            )

        return super().test_dataloader()
