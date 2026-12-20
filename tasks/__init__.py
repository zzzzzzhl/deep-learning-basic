from core import RENDERERS
from utils.visualize import plot_feature_maps, plot_attention_maps
from . import metrics
from .base_task import BaseTask
from .base_tracker import BaseTracker
from .supervised import (
    SupervisedTask, ClassificationTask, ClassificationTracker,
    DetectionTask, DetectionTracker, YOLOv1Task,
)
from .factory import create_task
from .hooks import Hook, HookManager, FeatureHook, FeatureHookGroup, FeatureMapHook

RENDERERS.register("feature_map")(plot_feature_maps)
RENDERERS.register("attention_map")(plot_attention_maps)

__all__ = [
    "metrics", "supervised",
    "create_task", "BaseTask", "SupervisedTask", "ClassificationTask", "DetectionTask", "YOLOv1Task",
    "BaseTracker", "ClassificationTracker", "DetectionTracker",
    "Hook", "HookManager", "FeatureHook", "FeatureHookGroup", "FeatureMapHook",
]
