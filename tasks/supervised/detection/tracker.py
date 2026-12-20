import torch

from .metrics import compute_map, detection_counts, detection_matches
from ...base_tracker import BaseTracker


class DetectionTracker(BaseTracker):
    """
        累计目标检测的匹配结果，按整个数据集计算检测指标
    """

    def __init__(self, metrics, match_iou_threshold):
        super().__init__(metrics)
        self.match_iou_threshold = match_iou_threshold
        self.collect_map = False
        self.collect_counts = False
        for metric in self.metrics.values():
            if metric is compute_map:
                self.collect_map = True
            else:
                self.collect_counts = True

        self.reset()

    def reset(self):
        """
            重置指标计数器，每轮验证或独立评测开始前调用
        """
        self.tp = 0  # 正确检出数量
        self.fp = 0  # 误检数量
        self.fn = 0  # 漏检数量
        self.map_scores = []
        self.map_labels = []
        self.map_correct = []
        self.target_labels = []

    def _update_map(self, predictions, targets, image_size):
        """
            按图片匹配，跨批次只保留计算 mAP@50 所需的数据
        """
        for prediction, target in zip(predictions, targets, strict = True):
            correct = detection_matches(prediction, target, image_size, 0.5)
            self.map_scores.append(prediction["scores"])
            self.map_labels.append(prediction["labels"])
            self.map_correct.append(correct)
            self.target_labels.append(target["labels"])

    def update(self, predictions, targets, image_size, map_predictions = None):
        """
            累加一个批次的检测指标计数
            predictions：后处理后的预测结果
            targets：未经网格编码的真实标注
            image_size：输入图片的高度和宽度
            map_predictions：保留所有类别得分的预测，省略时使用传入的预测结果
        """
        if self.collect_map:
            if map_predictions is None:
                map_predictions = predictions
            self._update_map(map_predictions, targets, image_size)

        if not self.collect_counts:
            return

        for prediction, target in zip(predictions, targets, strict = True):
            tp, fp, fn = detection_counts(
                prediction,
                target,
                image_size,
                self.match_iou_threshold
            )

            self.tp += tp
            self.fp += fp
            self.fn += fn

    def compute(self):
        """
            按整个数据集统计指标，避免将各批次的 AP 直接取平均
        """
        results = {}

        for name, metric in self.metrics.items():
            if metric is compute_map:
                if not self.map_scores:
                    results[name] = 0.0
                    continue

                results[name] = metric(
                    torch.cat(self.map_scores),
                    torch.cat(self.map_labels),
                    torch.cat(self.map_correct),
                    torch.cat(self.target_labels)
                )
            else:
                results[name] = metric(self.tp, self.fp, self.fn)

        return results
