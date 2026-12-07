import json
import random
from collections import defaultdict
from pathlib import Path

from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


class COCODataset(Dataset):
    def __init__(self, train=True, image_size=256, data_dir=None,
                 annotation_dir=None, check_files=True):
        self.train = train
        data_dir = Path(data_dir) if data_dir is not None else Path(__file__).parent / "data"
        # 优先使用保存的原始标注，也兼容官方压缩包的 annotations 目录。
        if annotation_dir is None:
            annotation_dir = data_dir / "original_annotations"
            if not annotation_dir.is_dir():
                annotation_dir = data_dir / "annotations"
        annotation_dir = Path(annotation_dir)
        split = "train2017" if train else "val2017"
        self.image_dir = data_dir / split

        with open(annotation_dir / f"captions_{split}.json", encoding="utf-8") as f:
            annotations = json.load(f)

        self.images = annotations["images"]
        self.captions = defaultdict(list)
        for annotation in annotations["annotations"]:
            self.captions[annotation["image_id"]].append(annotation["caption"])

        if any(not self.captions[image["id"]] for image in self.images):
            raise ValueError("标注中有图片缺少文本描述")

        # 不静默跳过缺失图片，避免误把不完整下载当作全量训练。
        if check_files:
            missing = [image["file_name"] for image in self.images
                       if not (self.image_dir / image["file_name"]).is_file()]
            if missing:
                raise FileNotFoundError(
                    f"{split} 共 {len(self.images)} 张，仍缺少 {len(missing)} 张图片。"
                    f"请等待下载完成；例如缺少：{missing[0]}"
                )

        # 保持长宽比，中心裁剪；不翻转，避免与描述中的左右方向冲突。
        self.transform = transforms.Compose([
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        ])

    def __len__(self):
        # 每轮遍历所有图片，每张图片选择一条描述。
        return len(self.images)

    def __getitem__(self, index):
        info = self.images[index]
        with Image.open(self.image_dir / info["file_name"]) as image:
            image = self.transform(image.convert("RGB"))

        captions = self.captions[info["id"]]
        caption = random.choice(captions) if self.train else captions[0]
        return image, caption


def get_loader(batch_size=8, train=True, image_size=256, num_workers=0,
               data_dir=None, annotation_dir=None):
    dataset = COCODataset(
        train=train, image_size=image_size, data_dir=data_dir,
        annotation_dir=annotation_dir,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=num_workers,
        drop_last=False,
    )
