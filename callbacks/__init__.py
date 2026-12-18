from core import RENDERERS
from utils.visualize import plot_curve_grid, plot_detection
from .callback import (
    Callback, CallbackManager, SaveCheckpointCallback, LoggerCallback, VisualizationCallback
)
from .logger import get_logger, log_run_config

RENDERERS.register("curve_grid")(plot_curve_grid)
RENDERERS.register("detection")(plot_detection)

__all__ = [
    "Callback", "CallbackManager", "SaveCheckpointCallback", "LoggerCallback", "VisualizationCallback",
    "get_logger", "log_run_config",
]
