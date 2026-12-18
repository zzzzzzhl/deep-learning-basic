from core import RENDERERS
from utils.visualize import plot_feature_maps
from . import metrics
from .base_task import BaseTask
from .base_tracker import BaseTracker
from .supervised_task import SupervisedTask
from .classification import ClassificationTask, ClassificationTracker
from .detection import DetectionTask, DetectionTracker, YOLOv1Task
from .hooks import Hook, HookManager, FeatureHook, FeatureHookGroup, FeatureMapHook

RENDERERS.register("feature_map")(plot_feature_maps)

__all__ = [
    "metrics", "classification", "detection",
    "BaseTask", "SupervisedTask", "ClassificationTask", "DetectionTask", "YOLOv1Task",
    "BaseTracker", "ClassificationTracker", "DetectionTracker",
    "Hook", "HookManager", "FeatureHook", "FeatureHookGroup", "FeatureMapHook",
]
