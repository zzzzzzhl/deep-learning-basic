from .task import SupervisedTask
from .classification import ClassificationTask, ClassificationTracker
from .detection import DetectionTask, DetectionTracker, YOLOv1Task

__all__ = [
    "classification", "detection", "SupervisedTask",
    "ClassificationTask", "ClassificationTracker",
    "DetectionTask", "DetectionTracker", "YOLOv1Task",
]
