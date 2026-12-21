from pathlib import Path

from datasets.datasets import get_classes

from core import DataStore, builder
from utils import get_device
from .runners import TrainRunner, EvalRunner


"""
—————————————————————————————————————————— 实验入口 ——————————————————————————————————————————
"""

class Experiment:
    """
        统一管理实验配置、模型和数据，按运行模式协调训练与评测
    """

    def __init__(self, config_path):
        # 读取实验配置，选择运行设备
        self.config_path = Path(config_path).resolve()
        self.config = builder.build_config(self.config_path)
        self.device = get_device(self.config["trainer"]["device"])

        # 构建模型和任务，将任务移到运行设备
        self.data_store = DataStore()
        self.model_manager = builder.build_model_manager(self.config["models"])
        self.task = builder.build_task(self.config, self.model_manager)
        self.task.data_store = self.data_store
        self.task.to(self.device)

        # 数据管理器和训练器按需创建
        self.data_manager = None
        self.trainer = None

    def execute(self):
        """
            根据运行模式选择只训练、只评测或训练后评测
        """
        mode = self.config["run_mode"]
        if mode not in ("train", "eval", "train_eval"):
            raise ValueError(f"不支持的 run_mode：{mode}，请选择 train、eval 或 train_eval")

        if mode == "eval":
            return self.evaluate(self.config["evaluator"]["checkpoint_path"])

        trainer = self.train()
        if mode == "train_eval":
            return self.evaluate()
        return trainer

    def train(self):
        # 从头训练时按配置加载预训练权重
        train_config = self.config["trainer"]
        resume_path = train_config["resume_path"]
        if resume_path is None:
            self.load_pretrained()
        else:
            checkpoint = self._restore_checkpoint(resume_path)

        # 准备训练集和验证集
        self.data_manager = builder.build_data_manager(
            self.config["data"], "train", self.data_manager
        )

        # 构建训练器及其依赖
        self.optimizer = self.build_optimizer()
        self.scheduler = self.build_scheduler()
        self.train_callback_manager = self.prepare_stage("train", self.data_manager.get("train"))
        trainer = self.build_trainer()

        # 复用已读取的断点，恢复优化器、调度器和训练轮次
        if resume_path is not None:
            trainer.restore_training_state(checkpoint)
            del checkpoint

        # 训练完成后保留训练器，供后续评测使用
        trainer.fit(
            epochs = train_config["epochs"],
            val_interval = train_config["val_interval"]
        )
        self.trainer = trainer
        return trainer

    def evaluate(self, checkpoint_path=None):
        """独立评测读取权重，训练后直接评测当前模型。"""
        if self.trainer is None or checkpoint_path is not None:
            checkpoint_path = self.load_checkpoint(checkpoint_path)

        eval_args = self.config["evaluator"].copy()
        eval_args.pop("checkpoint_path")
        self.data_manager = builder.build_data_manager(self.config["data"], "test", self.data_manager)
        self.eval_callback_manager = self.prepare_stage("eval", self.data_manager.get("test"))

        self.evaluator = self.build_evaluator(checkpoint_path)
        return self.evaluator.evaluate(**eval_args)

    def load_pretrained(self):
        self.model_manager.load_pretrained(self.config.get("pretrained") or {})

    def load_checkpoint(self, checkpoint_path=None):
        """独立评测时加载完整任务权重。"""
        if checkpoint_path is None:
            checkpoint_path = self.config["evaluator"]["checkpoint_path"]
        if not checkpoint_path:
            raise ValueError("独立评测需要配置 evaluator.checkpoint_path 或传入权重路径")

        self._restore_checkpoint(checkpoint_path)
        return checkpoint_path

    def _restore_checkpoint(self, path):
        """
            构建数据加载器前恢复任务权重和归一化参数
        """
        checkpoint = self.task.load_checkpoint(path)
        data = self.config["data"]
        normalize = checkpoint.get("normalize")
        if data.get("normalize") != normalize:
            data["normalize"] = normalize
            if self.data_manager is not None and "test" in self.data_manager.loaders:
                self.data_manager.remove("test")
        return checkpoint

    def prepare_stage(self, stage, loader):
        """
            准备任务的阶段钩子，返回当前运行器使用的回调管理器
        """
        visualization = self.config["visualization"]
        directory = self.config_path.parent
        requests = builder.build_sample_requests(self.config["hooks"], visualization, stage)
        self.task.hook_manager.configure(stage, self.task.get_model, requests)

        renderers = builder.build_renderers(
            visualization, stage,
            classes = get_classes(loader.dataset),
            normalize = self.config["data"].get("normalize"),
            directory = directory
        )
        return builder.build_callback_manager(
            self.config.get("callbacks"), stage,
            renderers = renderers, directory = directory
        )

    def build_optimizer(self):
        config = self.config["optimizer"]
        optimizer = builder.build_optimizer(config, self.task.parameters())
        defaults = getattr(optimizer, "defaults", {})
        if isinstance(config, dict) and "lr" in defaults:
            config.setdefault("lr", defaults["lr"])
        return optimizer

    def build_scheduler(self):
        return builder.build_scheduler(self.config.get("scheduler"), self.optimizer)

    def build_trainer(self):
        return TrainRunner(
            task = self.task,
            optimizer = self.optimizer,
            data_manager = self.data_manager,
            scheduler = self.scheduler,
            device = self.device,
            callback_manager = self.train_callback_manager,
            config = self.config
        )

    def build_evaluator(self, checkpoint_path = None):
        return EvalRunner(
            task = self.task,
            device = self.device,
            data_manager = self.data_manager,
            callback_manager = self.eval_callback_manager,
            config = self.config,
            checkpoint_path = checkpoint_path
        )
