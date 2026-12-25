from pathlib import Path

from core import DATASETS, MODELS, MODULES, TASKS
from ..task import SupervisedTask
from .tracker import ClassificationTracker


@TASKS.register("ClassificationTask")
class ClassificationTask(SupervisedTask):
    """复用监督学习训练流程，独立评估时按配置统计分类指标。"""

    default_config = {
        "metrics": [{"type": "Accuracy"}]
    }

    @staticmethod
    def apply_args(config, args):
        """只覆盖命令行显式给出的字段，保留实验配置中的其他设置。"""
        options = vars(args)
        if "epochs" in options:
            trainer = config["trainer"]
            scheduler = config.get("scheduler") or {}
            # YAML 中 T_max: *epochs 在解析后已是独立的数值。
            if scheduler.get("T_max") == trainer.get("epochs") and "T_max" in scheduler:
                scheduler["T_max"] = args.epochs
            trainer["epochs"] = args.epochs
        if "learning_rate" in options:
            config["optimizer"]["lr"] = args.learning_rate
        if "optimizer" in options:
            config["optimizer"]["type"] = args.optimizer
        if "batch_size" in options:
            config["data"]["batch_size"] = args.batch_size

        if "model" in options or "dataset" in options:
            model, = config["models"].values()
            if "model" in options:
                _select_model(config, model, args.model)
            if "dataset" in options:
                _select_dataset(config["data"], model, args.dataset)

    @staticmethod
    def config_from_args(args):
        """按注册的分类模型和数据集补齐输入尺寸、通道数和分类头。"""
        from datasets.datasets.utils import classification_data

        stem = _model_preset(args.model)["stem"]
        image_size = MODULES.get(stem).default_config.get("image_size")
        dataset = _dataset_preset(args.dataset)
        model = {
            "type": args.model,
            "stem": {"in_channels": dataset["in_channels"]},
            "head": {"type": "ClassificationHead", "num_classes": dataset["num_classes"]}
        }
        return {
            "run_mode": "train_eval",
            "task": {"type": "ClassificationTask"},
            "models": {args.model: model},
            "data": classification_data(args.dataset, args.batch_size, image_size),
            "loss": {"type": "CrossEntropyLoss"},
            "optimizer": {"type": args.optimizer, "lr": args.learning_rate},
            "scheduler": {"type": "CosineAnnealingLR", "T_max": args.epochs},
            "trainer": {"epochs": args.epochs, "val_interval": 5}
        }

    def __init__(self, model, criterion, metrics = None, encoder = None, val_criterion = None):
        super().__init__(
            model, criterion, encoder = encoder, metrics = metrics, val_criterion = val_criterion
        )
        self.metric_tracker = ClassificationTracker(self.metrics)

    def get_target_score(self, predictions):
        """
            每个样本取最高类别得分，求和后作为本批次的求导目标
        """
        return predictions.amax(dim = -1).sum()

    def reset_metrics(self):
        self.metric_tracker.reset()

    def compute_metrics(self):
        return self.metric_tracker.compute()

    def validation_step(self, batch):
        _, targets = self.unpack_batch(batch)
        loss, predictions = self._shared_step(batch)
        self.metric_tracker.update(predictions, targets)
        return loss

    def on_test_start(self):
        self.reset_metrics()

    def test_step(self, batch):
        _, targets = self.unpack_batch(batch)
        predictions = self.forward_batch(batch)
        self.record_batch(batch, predictions)
        self.metric_tracker.update(predictions, targets)

    def on_test_end(self):
        return self.compute_metrics()


def _model_preset(name):
    if name not in MODELS or "stem" not in MODELS.get_metadata(name):
        raise ValueError(f"未找到分类模型预设：{name}")
    return MODELS.get_metadata(name)


def _dataset_preset(name):
    if name not in DATASETS or "num_classes" not in DATASETS.get_metadata(name):
        raise ValueError(f"未找到分类数据集预设：{name}")
    return DATASETS.get_metadata(name)


def _select_model(config, model, name):
    if model["type"] == name:
        return
    preset = _model_preset(name)
    if preset["stem"] != _model_preset(model["type"])["stem"]:
        # 切换模型系列时，原主干参数和 Grad-CAM 的层名已不适用。
        model.pop("stem", None)
        model.pop("backbone", None)
        config.get("visualization", {}).pop("grad_cam", None)
    elif name == "ViTHuge14":
        # 14 像素的图像块无法使用连续四次步长为 2 的卷积嵌入。
        stem = model.get("stem", {})
        if stem.get("patch_embedding", {}).get("type") == "ConvPatchEmbedding":
            stem.pop("patch_embedding")
    model["type"] = name


def _select_dataset(data, model, name):
    dataset = _dataset_preset(name)
    for split in ("train_datasets", "val_datasets", "test_datasets"):
        for item in data.get(split, []):
            if item["type"] != name:
                item["type"] = name
                item["data_dir"] = str(Path(item["data_dir"]).with_name(name))

    model.setdefault("stem", {})["in_channels"] = dataset["in_channels"]
    model["head"]["num_classes"] = dataset["num_classes"]
    for step in data.get("train_batch_transform", []):
        for transform in step.get("transforms", [step]):
            if transform["type"] in ("CutMix", "MixUp"):
                transform["num_classes"] = dataset["num_classes"]
