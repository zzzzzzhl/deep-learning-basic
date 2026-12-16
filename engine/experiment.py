from abc import ABC, abstractmethod
from pathlib import Path
from weights import load_weights
# 导入项目组件，执行自定义注册装饰器。
import datasets
import models
import optimizer
import scheduler
import utils.loss

from core import builder, load_config
from utils import get_device
from .evaluator import BaseEvaluator
from .trainer import BaseTrainer
from .tasks import ClassificationTask, SupervisedTask
from .tasks.implementations.detection import DetectionTask
"""
—————————————————————————————————————————— 所有组装的基类 ————————————————————————————————————————
"""

class BaseExperiment(ABC):
    """按配置组装训练组件，子类决定如何将模型和损失函数组合成任务。

    启动类，模型加载的全部封装，

    第一步先加载配置
    """

    def __init__(self, config_path):
        self.config = load_config(config_path)
        self.fit_args = self.config["trainer"].copy()
        self.device = get_device(self.fit_args.pop("device"))

    def load_pretrained(self):
        """
            根据配置加载各个模型的预训练权重
        """
        pretrained = self.config.get("pretrained", {})

        for name, config in pretrained.items():
            model = self.models[name]
            config = config.copy()

            target = config.pop("target", None)

            if target is not None:
                model = model.get_submodule(target)

            load_weights(model, **config)
            
    def build_data(self):
        data_module = builder.build_data_module(self.config["data_module"])
        data_module.setup()
        return data_module

    def build_models(self):
        return builder.build_models(self.config["models"])

    def build_loss(self):
        return builder.build_loss(self.config["loss"])

    @abstractmethod
    def build_task(self):
        """使用 self.models 和 self.criterion 创建具体任务。"""
        pass

    def build_optimizer(self):
        return builder.build_optimizer(self.config["optimizer"], self.task.parameters())

    def build_scheduler(self):
        return builder.build_scheduler(self.config.get("scheduler"), self.optimizer)

    def build_callbacks(self):
        return builder.build_callbacks(self.config["callbacks"])

    def build_trainer(self):
        return BaseTrainer(
            task=self.task,
            optimizer=self.optimizer,
            train_loader=self.train_loader,
            val_loader=self.val_loader,
            scheduler=self.scheduler,
            device=self.device,
            callbacks=self.callbacks,
            config=self.config,
        )

    def _prepare_task(self):
        """训练和评估共用的数据与任务初始化。"""
        self.data_module = self.build_data()
        self.models = self.build_models()
        self.criterion = self.build_loss()
        # 先将任务迁移到训练设备，再把参数交给优化器。
        self.task = self.build_task().to(self.device)

    def _default_checkpoint(self):
        for callback in self.config["callbacks"]:
            if callback["type"] == "checkpoint":
                return Path(callback["save_dir"]) / "last.pt"
        raise ValueError("未启用 checkpoint，请通过 checkpoint_path 指定权重文件")

    def evaluate(self, checkpoint_path=None):
        """加载指定权重并评估测试集，默认读取训练目录下的 last.pt。"""
        if checkpoint_path is None:
            checkpoint_path = self._default_checkpoint()

        self._prepare_task()
        evaluator = BaseEvaluator(self.task, self.device)
        evaluator.load_checkpoint(checkpoint_path)
        return evaluator.evaluate(self.data_module.test_dataloader())

    def run(self):
        self._prepare_task()
        self.load_pretrained()
        self.train_loader = self.data_module.train_dataloader()
        self.val_loader = self.data_module.val_dataloader()
        self.optimizer = self.build_optimizer()
        self.scheduler = self.build_scheduler()
        self.callbacks = self.build_callbacks()

        self.trainer = self.build_trainer()
        self.trainer.fit(**self.fit_args)
        return self.trainer

"""
—————————————————————————————————————————— 监督模型的组装基类 ————————————————————————————————————————
"""

class SupervisedExperiment(BaseExperiment):
    """自动将唯一的模型和损失函数组装为监督学习任务。"""

    task_class = SupervisedTask

    def build_task(self, **kwargs):
        if len(self.models) != 1:
            raise ValueError(
                f"默认监督学习任务需要 1 个模型，当前有 {len(self.models)} 个。"
                "多模型任务请重写 build_task()。"
            )
        model, = self.models.values()
        return self.task_class(model, self.criterion, **kwargs)

"""
—————————————————————————————————————————— 分类任务的组装 ————————————————————————————————————————
"""

class ClassificationExperiment(SupervisedExperiment):
    task_class = ClassificationTask

    def build_task(self):
        return super().build_task(metrics=self.config.get("metrics"))

"""
—————————————————————————————————————————— 检测任务的组装 ————————————————————————————————————————
"""

class DetectionExperiment(SupervisedExperiment):
    """目标检测实验基类。"""

    task_class = DetectionTask

    def build_task(self):
        metrics = builder.build_metrics(self.config.get("metrics") or [])

        task = super().build_task(
            postprocess_config = self.config["postprocess"],
            match_iou_threshold = self.config["match_iou_threshold"],
            metrics = metrics
        )

        task.encoder = getattr(
            task.model, "encode_targets", None
        )

        return task
