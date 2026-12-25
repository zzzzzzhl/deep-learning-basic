from pathlib import Path

from core import Config, builder
from .optimizer import build_optimizer
from .scheduler import build_scheduler
from .runners import BaseRunner, TrainRunner, EvalRunner


"""
—————————————————————————————————————————— 实验入口 ——————————————————————————————————————————
"""

class Experiment:
    """
        统一管理实验配置、模型和数据，按运行模式协调训练与评测
    """

    def __init__(self, config_path = None, overrides = None, *, args = None):
        self._load_config(config_path, overrides, args)
        self._init_device()
        self._init_task()
        self.trainer = None

    def execute(self):
        """
            根据运行模式选择只训练、只评测或训练后评测
        """
        mode = self.config["run_mode"]
        if mode not in ("train", "eval", "train_eval"):
            raise ValueError(f"不支持的 run_mode：{mode}，请选择 train、eval 或 train_eval")

        if mode == "eval":
            return self.evaluate()

        trainer = self.train()
        if mode == "train_eval":
            return self.evaluate()
        return trainer

    def train(self):
        # 从头训练时按配置加载预训练权重
        resume_path = self.config["trainer"].get("resume_path")
        if resume_path is None:
            self.load_pretrained()
        else:
            checkpoint = self._restore_checkpoint(resume_path)

        # 准备训练集和验证集
        self.data_manager.load("train")

        # 构建训练器及其依赖
        self.optimizer = build_optimizer(self.config["optimizer"], self.task.parameters())
        self.scheduler = build_scheduler(self.config.get("scheduler"), self.optimizer)
        trainer = self.build_trainer()

        # 复用已读取的断点，恢复优化器、调度器和训练轮次
        if resume_path is not None:
            trainer.restore_training_state(checkpoint)
            del checkpoint

        # 训练完成后保留训练器，供后续评测使用
        trainer.fit()
        self.trainer = trainer
        return trainer

    def evaluate(self, checkpoint_path=None):
        """独立评测读取权重，训练后直接评测当前模型。"""
        if self.trainer is None or checkpoint_path is not None:
            checkpoint_path = self.load_checkpoint(checkpoint_path)

        self.data_manager.load("test")

        self.evaluator = self.build_evaluator(checkpoint_path)
        return self.evaluator.evaluate()

    def load_pretrained(self):
        self.model_manager.load_pretrained(self.config.get("pretrained", {}))

    def load_checkpoint(self, checkpoint_path=None):
        """独立评测时加载完整任务权重。"""
        if checkpoint_path is None:
            evaluator = self.config.get("evaluator") or {}
            checkpoint_path = evaluator.get("checkpoint_path")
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
            if "test" in self.data_manager.loaders:
                self.data_manager.remove("test")
        return checkpoint

    def build_trainer(self):
        return TrainRunner.build(
            task = self.task,
            optimizer = self.optimizer,
            data_manager = self.data_manager,
            scheduler = self.scheduler,
            device = self.device,
            monitor = self.monitor,
            config = self.config
        )

    def build_evaluator(self, checkpoint_path = None):
        return EvalRunner.build(
            task = self.task,
            device = self.device,
            data_manager = self.data_manager,
            monitor = self.monitor,
            config = self.config,
            checkpoint_path = checkpoint_path
        )

    def _load_config(self, config_path, overrides, args):
        """从 YAML 或分类实验参数生成配置，统一使用实验目录保存结果。"""
        if config_path is None and args is None:
            raise ValueError("请提供 config_path 或 args")

        if config_path is not None:
            self.config_path = Path(config_path).resolve()
            self.directory = self.config_path.parent
            self.config = Config.load(self.config_path, overrides)
            if args is not None:
                from tasks import ClassificationTask

                ClassificationTask.apply_args(self.config, args)
            return

        from tasks import ClassificationTask

        self.config_path = None
        self.directory = Path(getattr(args, "directory", ".")).resolve()
        self.config = Config.prepare(ClassificationTask.config_from_args(args), overrides)

    def _init_device(self):
        """先分配数据加载进程，再为主进程设置线程数和运行设备。"""
        self.data_manager = builder.build_data_manager(self.config)
        self.device = BaseRunner.setup_device(self.config, self.data_manager.config["num_workers"])

    def _init_task(self):
        """构建模型和任务，将监控模块初始化的钩子管理器绑定到任务。"""
        self.model_manager = builder.build_model_manager(self.config)
        self.task = builder.build_task(self.config, self.model_manager)
        self.task.to(self.device)
        self.monitor = builder.build_monitoring_manager(
            self.config, task = self.task, directory = self.directory
        )
