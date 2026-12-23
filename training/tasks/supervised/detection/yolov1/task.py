from core import TASKS
from ..task import DetectionTask
from . import ops


@TASKS.register("YOLOv1Task")
class YOLOv1Task(DetectionTask):
    """
        复用检测任务的训练和评测流程，按检测头的配置编码标签、解码预测结果
    """

    def __init__(self, model, criterion, postprocess_config,
                 match_iou_threshold, metrics = None, val_criterion = None):
        super().__init__(
            model, criterion, postprocess_config, match_iou_threshold,
            metrics = metrics, val_criterion = val_criterion
        )
        self.encoder = self.encode_targets

    def encode_targets(self, targets, image_size):
        head = self.model.head
        return ops.encode_targets(targets, image_size, head.grid_size, head.num_classes)

    def decode(self, predictions):
        return ops.decode(predictions, self.model.head.num_classes)
