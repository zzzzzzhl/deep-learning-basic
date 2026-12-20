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

    def decode(self, predictions):
        """
            默认使用模型直接返回的边界框和类别得分，其他预测格式由子类解码
        """
        return predictions

    def training_step(self, batch):
        """
            训练和绘图共用一次预测。只对选中的样本做后处理，不参与反向传播和指标累计
        """
        loss, predictions = self._shared_step(batch)
        self._collect_predictions(predictions)
        return loss

    def inference_step(self, inputs):
        predictions = self(inputs)
        self._collect_predictions(predictions)

    def _collect_predictions(self, predictions):
        """
            训练和固定样本绘图只处理选中的预测框
        """
        if self.output_indices:
            self.outputs = self.postprocess_selected(predictions, self.output_indices)

    def postprocess_selected(self, predictions, output_indices):
        """
            仅处理绘图需要的预测框，保留批内位置用于匹配图片
        """
        if isinstance(predictions, tuple):
            boxes, scores = predictions
            selected = (
                boxes.detach()[output_indices].cpu(),
                scores.detach()[output_indices].cpu()
            )
        else:
            selected = predictions.detach()[output_indices].cpu()
        results = self.postprocess(selected)
        return dict(zip(output_indices, results, strict = True))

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

        results = self._collect_batch(
            predictions, targets, images.shape[-2:], return_results = True
        )
        if self.output_indices:
            self.outputs = results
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
