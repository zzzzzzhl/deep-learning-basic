from models.detectors import YOLOv1
from . import metrics
from .task import DetectionTask
from .tracker import DetectionTracker
from .yolo import YOLOv1Task

DETECTION_TASKS = {
    YOLOv1: YOLOv1Task
}

__all__ = ["DetectionTask", "YOLOv1Task", "DetectionTracker", "metrics", "yolo", "DETECTION_TASKS"]
