from torch.utils._pytree import tree_map

from core import Config, TASKS
from ..task import SupervisedTask
from .tracker import DetectionTracker
from utils import move_to_device
from utils.ops import detection_postprocess


@TASKS.register("DetectionTask")
class DetectionTask(SupervisedTask):
    """
        通用目标检测任务
    """

    def __init__(self, model, criterion, postprocess_config,
                 match_iou_threshold, metrics = None):
        super().__init__(model, criterion, metrics=metrics)

        self.postprocess_config = postprocess_config
        self.metric_tracker = DetectionTracker(self.metrics, match_iou_threshold)

    @classmethod
    def from_config(cls, config, model):
        """
            补齐检测后处理和真实框匹配的阈值
        """
        defaults = {"threshold": 0.5, "iou_threshold": 0.5}
        config["postprocess"] = Config.merge_config(defaults, config.get("postprocess", {}))
        config.setdefault("match_iou_threshold", 0.5)

        return super().from_config(
            config, model,
            postprocess_config = config["postprocess"],
            match_iou_threshold = config["match_iou_threshold"]
        )

    def validation_step(self, batch):
        """
            验证时计算损失并累计检测指标
        """
        images, targets = self.unpack_batch(batch)
        loss, predictions = self._shared_step(batch)

        self._collect_batch(predictions, targets, images.shape[-2:])

        return loss

    def get_target_score(self, predictions):
        """
            每张图取过滤和非极大值抑制前的最高检测得分
        """
        _, scores = self.decode(predictions)
        return scores.flatten(1).amax(dim = 1).sum()

    def on_test_start(self):
        """
            独立评估开始前重置指标计数器
        """
        self.reset_metrics()

    def test_step(self, batch):
        """
            对一个批次进行预测并累计检测指标
        """
        images, targets = self.unpack_batch(batch)

        predictions = self.forward_batch(batch)

        results = self._collect_batch(
            predictions, targets, images.shape[-2:], return_results = True
        )
        self.record_batch(batch, predictions, results = results)
        return results

    def on_test_end(self):
        """
            独立评估结束后返回整个数据集的检测指标
        """
        return self.compute_metrics()

    def reset_metrics(self):
        self.metric_tracker.reset()

    def compute_metrics(self):
        return self.metric_tracker.compute()

    def decode(self, predictions):
        """
            默认使用模型直接返回的边界框和类别得分，其他预测格式由子类解码
        """
        return predictions

    def postprocess(self, predictions):
        """
            解码并处理模型预测结果
        """
        boxes, scores = self.decode(predictions)

        return detection_postprocess(
            boxes,
            scores,
            **self.postprocess_config
        )

    def select_predictions(self, predictions, positions):
        """
            训练及固定样本仅处理选中的预测，独立评测复用已完成的后处理
        """
        selected = tree_map(lambda value: value[positions].cpu(), predictions)
        results = self.postprocess(selected)
        return dict(zip(positions, results, strict = True))

    def _collect_batch(self, predictions, targets, image_size, return_results = False):
        """
            每批只解码一次，匹配和跨批次统计放在 CPU 上完成
        """
        if not self.metrics and not return_results:
            return

        boxes, scores = self.decode(predictions)
        boxes = boxes.detach().cpu()
        scores = scores.detach().cpu()
        targets = move_to_device(targets, "cpu")

        results = None
        map_results = None
        # 独立评测即使只统计 mAP 或没有配置指标，也要返回可视化所需的预测框
        if self.metric_tracker.collect_counts or return_results:
            results = detection_postprocess(boxes, scores, **self.postprocess_config)

        if self.metric_tracker.collect_map:
            # AP 需要完整的得分排序，不能用展示图片时的阈值提前过滤
            map_results = detection_postprocess(
                boxes, scores, threshold = None,
                iou_threshold = self.postprocess_config["iou_threshold"]
            )

        self.metric_tracker.update(results, targets, image_size, map_results)

        return results
