from core.builder import build_transform


class ClassificationTransform:
    """只对分类样本中的图片执行变换，保留原始标签。"""

    def __init__(self, configs):
        self.transform = build_transform(configs)

    def __call__(self, sample):
        image, label = sample
        image = self.transform(image)
        return image, label
