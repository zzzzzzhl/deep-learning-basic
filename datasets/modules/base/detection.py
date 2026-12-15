from core import get_defaults, builder
from .data_module import BaseDataModule


_defaults = get_defaults("detection_data")


class DetectionDataModule(BaseDataModule):
    """目标检测数据加载基类。"""

    dataset_class = None

    def __init__(self, data_dir, batch_size, num_workers,
                 train_transform=None, val_transform=None,
                 test_transform=None,
                 collate_fn=_defaults["collate_fn"]):

        super().__init__(
            data_dir=data_dir,
            batch_size=batch_size,
            num_workers=num_workers,
            train_transform=builder.build_transform(train_transform),
            val_transform=builder.build_transform(val_transform),
            test_transform=builder.build_transform(test_transform),
            collate_fn=collate_fn
        )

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
