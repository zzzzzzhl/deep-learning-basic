from abc import ABC, abstractmethod
# 导入项目组件，执行自定义注册装饰器。
from callbacks import CallbackManager
from datasets import DataManager
from models import ModelManager

from core import ConfigManager, builder
from utils import get_device
from .runners import TrainRunner, EvalRunner
from tasks import SupervisedTask, ClassificationTask, DetectionTask
from tasks.detection import DETECTION_TASKS
"""
—————————————————————————————————————————— 所有组装的基类 ————————————————————————————————————————
"""

class BaseExperiment(ABC):
    """
        对上层的接口，统筹管理所有的模块
        初始化的时候加载配置，根据配置生成模型，运行设备，加载数据集
        根据选择的模式进行训练，评估或训练完评估，
        差异点主要是不同任务需要的损失变化映射等，因此task会需要继承并重载
    """

    def __init__(self, config_path):
        self.config_manager = ConfigManager(config_path)
        self.model_manager = ModelManager()
        models = builder.build_models(self.config_manager["models"])
        for name, model in models.items():
            self.model_manager.register(name, model)

        components = builder.build_data_components(self.config_manager["data_manager"])
        sources = components.pop("sources")
        self.data_manager = DataManager(**components)
        for name, source in sources.items():
            self.data_manager.register(name, source)

        self.device = get_device(self.config_manager.device)
        self.task = self.build_task()
        self.task.to(self.device)
        self.trainer = None

    @property
    def config(self):
        return self.config_manager.config

    @property
    def models(self):
        return self.model_manager.models

    def load_pretrained(self):
        self.model_manager.load_pretrained(self.config_manager.get("pretrained") or {})

    def load_checkpoint(self, checkpoint_path=None):
        """独立评测时加载完整任务权重。"""
        if checkpoint_path is None:
            checkpoint_path = self.config_manager.checkpoint_path
        if not checkpoint_path:
            raise ValueError("独立评测需要配置 evaluator.checkpoint_path 或传入权重路径")

        self.task.load_checkpoint(checkpoint_path)
        return checkpoint_path

    @abstractmethod
    def build_task(self):
        """由具体实验组装任务。"""
        pass

    def build_optimizer(self):
        return builder.build_optimizer(self.config_manager["optimizer"], self.task.parameters())

    def build_scheduler(self):
        return builder.build_scheduler(self.config_manager["scheduler"], self.optimizer)

    def build_hooks(self, stage):
        return builder.build_hooks(self.config_manager["visualization"], stage)

    def register_hooks(self, stage):
        """
            只替换当前阶段的配置，进入运行阶段后再挂载到模型
        """
        hooks = self.build_hooks(stage)
        self.task.hook_manager.clear_stage(stage)
        for name, hook in hooks.items():
            self.task.register_hook(name, hook, stage = stage)

    def build_callbacks(self, stage):
        return builder.build_callbacks(
            self.config_manager["callbacks"],
            stage = stage,
            visualization = self.config_manager["visualization"],
            classes = self.data_manager.classes
        )

    def build_trainer(self, train_loader, val_loader):
        return TrainRunner(
            task = self.task,
            optimizer = self.optimizer,
            train_loader = train_loader,
            val_loader = val_loader,
            scheduler = self.scheduler,
            device = self.device,
            callback_manager = self.train_callback_manager,
            config = self.config
        )

    def build_evaluator(self, checkpoint_path = None):
        return EvalRunner(
            task = self.task,
            device = self.device,
            callback_manager = self.eval_callback_manager,
            config = self.config,
            checkpoint_path = checkpoint_path
        )

    def evaluate(self, checkpoint_path=None):
        """独立评测读取权重，训练后直接评测当前模型。"""
        if self.trainer is None or checkpoint_path is not None:
            checkpoint_path = self.load_checkpoint(checkpoint_path)

        test_loader = self.data_manager.test_dataloader(**self.config_manager.eval_args)
        self.register_hooks("eval")

        self.eval_callback_manager = CallbackManager()
        for callback in self.build_callbacks("eval"):
            self.eval_callback_manager.register(callback)

        self.evaluator = self.build_evaluator(checkpoint_path)
        return self.evaluator.evaluate(test_loader)

    def train(self):
        resume_path = self.config_manager.resume_path
        if resume_path is None:
            self.load_pretrained()

        train_loader = self.data_manager.train_dataloader()
        val_loader = self.data_manager.val_dataloader()
        self.optimizer = self.build_optimizer()
        self.scheduler = self.build_scheduler()
        self.register_hooks("train")

        self.train_callback_manager = CallbackManager()
        for callback in self.build_callbacks("train"):
            self.train_callback_manager.register(callback)

        trainer = self.build_trainer(train_loader, val_loader)
        if resume_path is not None:
            trainer.load_checkpoint(resume_path)

        trainer.fit(**self.config_manager.fit_args)
        self.trainer = trainer
        return trainer

    def execute(self):
        """
            根据运行模式选择只训练、只评测或训练后评测
        """
        mode = self.config_manager.run_mode

        if mode == "eval":
            return self.evaluate(self.config_manager.checkpoint_path)

        trainer = self.train()
        if mode == "train_eval":
            return self.evaluate()
        return trainer

"""
—————————————————————————————————————————— 监督模型的组装基类 ————————————————————————————————————————
"""

class SupervisedExperiment(BaseExperiment):
    """自动将唯一的模型和损失函数组装为监督学习任务。"""

    task_class = SupervisedTask
    task_classes = {}

    def build_task(self, **kwargs):
        model = self.model_manager.get()
        criterion = builder.build_loss(self.config_manager["loss"])
        metrics = builder.build_metrics(self.config_manager["metrics"] or [])

        task_class = self.task_classes.get(type(model), self.task_class)
        task = task_class(model, criterion, metrics = metrics, **kwargs)
        task.model_name, = self.models
        return task

"""
—————————————————————————————————————————— 分类任务的组装 ————————————————————————————————————————
"""

class ClassificationExperiment(SupervisedExperiment):
    task_class = ClassificationTask

"""
—————————————————————————————————————————— 检测任务的组装 ————————————————————————————————————————
"""

class DetectionExperiment(SupervisedExperiment):
    """目标检测实验基类。"""

    task_class = DetectionTask
    task_classes = DETECTION_TASKS

    def build_task(self):
        return super().build_task(
            postprocess_config = self.config_manager["postprocess"],
            match_iou_threshold = self.config_manager["match_iou_threshold"]
        )
