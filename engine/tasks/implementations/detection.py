import torch

from ..base import SupervisedTask
from utils import move_to_device
from utils.metrics import compute_map, detection_counts, detection_matches
from utils.ops import detection_postprocess


class DetectionTask(SupervisedTask):
    """
        通用目标检测任务
    """

    def __init__(self, model, criterion, postprocess_config,
                 match_iou_threshold, metrics = None):
        super().__init__(model, criterion)

        self.postprocess_config = postprocess_config
        self.match_iou_threshold = match_iou_threshold
        self.metrics = metrics or {}
        self.collect_map = False
        self.collect_counts = False
        for metric in self.metrics.values():
            if metric is compute_map:
                self.collect_map = True
            else:
                self.collect_counts = True

        self.reset_metrics()

    def validation_step(self, batch):
        """
            验证时计算损失并累计检测指标
        """
        images, targets = batch
        loss, predictions = self._shared_step(batch)

        self._collect_batch(predictions, targets, images.shape[-2:])

        return loss

    def on_test_start(self):
        """
            独立评估开始前重置指标计数器
        """
        self.reset_metrics()

    def test_step(self, batch):
        """
            对一个批次进行预测并累计检测指标
        """
        images, targets = batch

        predictions = self(images)
        self._collect_batch(predictions, targets, images.shape[-2:])

    def on_test_end(self):
        """
            独立评估结束后返回整个数据集的检测指标
        """
        return self.compute_metrics()

    def reset_metrics(self):
        """
            重置指标计数器，每轮验证开始前调用
        """
        self.tp = 0  # 正确检出数量
        self.fp = 0  # 误检数量
        self.fn = 0  # 漏检数量
        self.map_scores = []
        self.map_labels = []
        self.map_correct = []
        self.target_labels = []

    def _collect_batch(self, predictions, targets, image_size):
        """
            每批只解码一次，匹配和跨批次统计放在 CPU 上完成
        """
        if not self.metrics:
            return

        boxes, scores = self.model.decode(predictions)
        boxes = boxes.detach().cpu()
        scores = scores.detach().cpu()
        targets = move_to_device(targets, "cpu")

        results = None
        map_results = None
        if self.collect_counts:
            results = detection_postprocess(boxes, scores, **self.postprocess_config)

        if self.collect_map:
            # AP 需要完整的得分排序，不能用展示图片时的阈值提前过滤
            map_results = detection_postprocess(
                boxes, scores, threshold = None,
                iou_threshold = self.postprocess_config["iou_threshold"]
            )

        self.update_metrics(results, targets, image_size, map_results)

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

    def update_metrics(self, predictions, targets, image_size, map_predictions = None):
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

    def compute_metrics(self):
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

    def postprocess(self, predictions):
        """
            解码并处理模型预测结果
        """
        boxes, scores = self.model.decode(predictions)

        return detection_postprocess(
            boxes,
            scores,
            **self.postprocess_config
        )
