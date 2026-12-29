from pathlib import Path
from time import perf_counter

import torch

from core import BaseManager, CALLBACKS
from utils import ops
from ..sampling import FixedSampleCache
from core.builder import split_param
from ..renderer import Renderer
from .factory import build_callbacks
from .functions import format_epoch, save_checkpoint
from .logger import get_logger, log_run_config


"""
—————————————————————————————————————————— 回调基类 ——————————————————————————————————————————
"""

class Callback:
    """
        训练和评测共用的回调基类，子类按需重写对应事件。
    """


"""
—————————————————————————————————————————— 回调管理 ——————————————————————————————————————————
"""

class CallbackManager(BaseManager):
    """
        按名称管理当前阶段的回调，执行监控管理器指定的方法
    """

    config_key = "callbacks"

    def __init__(self, callbacks = None):
        super().__init__()
        if callbacks is not None:
            self.callbacks = callbacks

    @classmethod
    def build(cls, config):
        manager = cls()
        manager.config = config
        return manager

    def prepare(self, stage, *, directory = None):
        """
            进入阶段时只创建本阶段的回调
        """
        self.callbacks = build_callbacks(self.config[stage], directory = directory)

    @property
    def callbacks(self):
        return list(self.items.values())

    @callbacks.setter
    def callbacks(self, callbacks):
        self.clear()
        if isinstance(callbacks, dict):
            for name, callback in callbacks.items():
                self.register(name, callback)
        else:
            for callback in callbacks:
                self.register(callback)

    def register(self, name, callback = None):
        """
            只传入回调时使用类名，同类回调按注册顺序追加编号
        """
        if callback is None:
            callback = name
            name = type(callback).__name__
            index = 2
            while name in self.items:
                name = f"{type(callback).__name__}_{index}"
                index += 1

        return super().register(name, callback)

    def call(self, name, func, *args, **kwargs):
        """
            调用指定回调的方法
        """
        callback = self.get(name)
        return getattr(callback, func)(*args, **kwargs)


"""
—————————————————————————————————————————— 损失采集回调 ——————————————————————————————————————————
"""

@CALLBACKS.register("loss")
class LossCallback(Callback):
    """
        分别统计训练和验证的各项损失，按实际样本数加权
    """

    supported_stage = "train"

    def __init__(self):
        from engine.trackers import LossTracker

        self.train = LossTracker()
        self.val = LossTracker()

    def on_epoch_begin(self, trainer):
        self.train.reset()
        self.val.reset()

    def on_loss(self, trainer):
        tracker = self.train if trainer.task.training else self.val
        losses = trainer.monitor.get_data("losses")
        batch_size = trainer.monitor.get_data("batch_size")
        tracker.update(losses, batch_size)

    def on_epoch_collect(self, trainer):
        results = {}
        if self.train.num_samples:
            results["train_losses"] = self.train.compute()
        if self.val.num_samples:
            results["val_losses"] = self.val.compute()
        return results


"""
—————————————————————————————————————————— 扩散模型验证 ——————————————————————————————————————————
"""

@CALLBACKS.register("diffusion_validation")
class DiffusionValidationCallback(Callback):
    """
        用固定验证样本单独评估不同时间步，共用前向结果，不计入训练和验证损失

        @param num_samples 取验证集前多少张图片统计误差
        @param sample_indices 统计样本中需要保留对比图的索引
        @param bands 频谱按半径划分的频带数
    """

    supported_stage = "train"

    def __init__(self, timesteps, num_samples, seed, bands, sample_indices):
        self.timesteps = timesteps
        self.num_samples = num_samples
        self.seed = seed
        self.bands = bands
        self.sample_indices = sample_indices
        self.cache = FixedSampleCache()

    def on_train_begin(self, trainer):
        loader = trainer.data_manager.get("val")
        count = min(self.num_samples, len(loader.dataset))
        if count <= 0 or any(index < 0 or index >= count for index in self.sample_indices):
            raise ValueError("sample_indices 必须在固定验证样本范围内")
        if not self.timesteps or min(self.timesteps) < 0 or max(self.timesteps) >= trainer.task.noise_scheduler.timesteps:
            raise ValueError("验证时间步超出噪声调度器范围")

        self.cache.load_indices(loader, {"val": range(count)})
        self.normalize = trainer.data_manager.get_context("normalize", "val")

    @torch.no_grad()
    def on_epoch_collect(self, trainer):
        task = trainer.task
        scheduler = task.noise_scheduler
        generator = torch.Generator().manual_seed(self.seed)
        losses = torch.zeros(len(self.timesteps))
        errors = torch.zeros(len(self.timesteps), self.bands)
        energy = torch.zeros(self.bands)
        examples = {}
        count = 0

        with task.evaluation_mode():
            for batch, selected in self.cache.batches({"val"}, task.visualization_batch):
                images, _ = task.unpack_batch(batch)
                original = self._pixels(images)
                energy += ops.radial_energy(original, self.bands).sum(dim = (0, 1))
                count += len(images)

                # 每张图独立生成一份噪声，不影响训练使用的随机数序列
                noise = torch.randn(images.shape, generator = generator).to(trainer.device)
                images = images.to(trainer.device)
                positions = {}
                for position, (index, _, _) in selected["val"].items():
                    if index in self.sample_indices:
                        positions[index] = position

                for row, step in enumerate(self.timesteps):
                    t = torch.full((len(images),), step, device = trainer.device, dtype = torch.long)
                    noisy = scheduler.add_noise(images, noise, t)
                    prediction = task.forward_batch((noisy, t, noise))
                    estimate = scheduler.predict_original(noisy, prediction, t)
                    restored = self._pixels(estimate)

                    losses[row] += (prediction - noise).square().flatten(1).mean(1).sum().cpu()
                    errors[row] += ops.radial_energy(restored - original, self.bands).sum(dim = (0, 1))
                    for index, position in positions.items():
                        examples.setdefault(index, {})[step] = (
                            original[position].clone(), self._pixels(noisy[position]), restored[position].clone()
                        )

        return {
            "timestep_mse": dict(zip(self.timesteps, (losses / count).tolist())),
            "spectral_error": {"steps": self.timesteps, "error": errors, "energy": energy},
            "denoising_examples": examples
        }

    def _pixels(self, images):
        """还原到实际显示的像素范围，频谱和对比图使用一致的图像。"""
        images = images.float().cpu()
        if self.normalize is not None:
            images = ops.denormalize_image(images, self.normalize["mean"], self.normalize["std"])
        return images.clamp(0, 1)


"""
—————————————————————————————————————————— 日志回调 ——————————————————————————————————————————
"""

@CALLBACKS.register("logger")
class LoggerCallback(Callback):
    """
        按阶段记录训练进度、评测权重和指标
    """

    def __init__(self, log_file):
        self.log_file = log_file

    def on_train_begin(self, trainer):
        self.logger = get_logger("train", self.log_file)
        self.start_time = perf_counter()
        self.logger.info("开始训练")
        if trainer.epoch > 0:
            self.logger.info(f"已恢复第 {trainer.epoch} 轮断点，从第 {trainer.epoch + 1} 轮继续训练")
        log_run_config(self.logger, trainer.config, trainer.device)

    def on_epoch_end(self, trainer):
        self.logger.info(format_epoch(trainer))

    def on_train_end(self, trainer):
        elapsed = int(perf_counter() - self.start_time)
        hours, remainder = divmod(elapsed, 3600)
        minutes, seconds = divmod(remainder, 60)
        self.logger.info(f"训练结束，总耗时 {hours}小时{minutes}分{seconds}秒")

    def on_test_begin(self, evaluator):
        self.logger = get_logger("evaluate", self.log_file)
        self.logger.info("开始评测")
        if evaluator.checkpoint_path is None:
            self.logger.info("使用当前模型权重评测")
        log_run_config(self.logger, evaluator.config, evaluator.device, evaluator.checkpoint_path)

    def on_test_end(self, evaluator):
        for name, value in evaluator.monitor.get_data("test_metrics", "history").items():
            self.logger.info(f"{name}: {value:.4f}")


"""
—————————————————————————————————————————— 权重保存回调 ——————————————————————————————————————————
"""

@CALLBACKS.register("checkpoint")
class SaveCheckpointCallback(Callback):
    """
        将当前训练状态保存到指定目录
    """

    supported_stage = "train"
    default_config = {"save_dir": "outputs/checkpoints"}

    def __init__(self, save_dir):
        self.save_dir = Path(save_dir)

    def save_best(self, trainer):
        self.save(trainer, "best.pt")

    def save_epoch(self, trainer):
        self.save(trainer, f"epoch_{trainer.epoch}.pt")

    def save_last(self, trainer):
        self.save(trainer, "last.pt")

    def save(self, trainer, filename):
        save_checkpoint(trainer, self.save_dir / filename)


"""
—————————————————————————————————————————— 可视化回调 ——————————————————————————————————————————
"""

@CALLBACKS.register("visualization")
class VisualizationCallback(Callback):
    """
        接收本次绘图的数据，按样本所属轮次保存
    """

    def __init__(self, renderer, save_dir, params, provider = None):
        self.renderer = renderer
        self.provider = provider
        self.save_dir = Path(save_dir)
        self.compare, self.params = split_param(params, "compare")
        self.paths = None
        self.epoch = None

    def output_paths(self):
        """仅被组合图引用时记录路径，同一轮按样本索引和输入组合区分。"""
        if self.paths is None:
            self.paths = {}
        return self.paths

    def sample_inputs(self, records, requires):
        """
            默认逐个绘制，指定 compare 后按轮次、样本和其余变换参数分组
            每组按变换的执行顺序排列，只保留绘图需要的字段
        """
        groups = {}
        for record in records:
            index = record["index"]
            epoch = record["epoch"]
            values = {key: record["data"][key] for key in requires}
            variant = record.get("variant", {})
            if self.compare is not None:
                if not isinstance(variant, dict) or self.compare not in variant:
                    raise ValueError(f"样本变换没有提供对比字段 {self.compare}")
                label, variant = split_param(variant, self.compare)

            if isinstance(variant, dict):
                variant = "_".join(f"{key}_{value}" for key, value in variant.items())

            data = {"index": index}
            if variant:
                data["variant"] = variant
            if self.compare is None:
                yield epoch, {**data, **values}
                continue

            group = groups.setdefault((epoch, index, variant), {**data, "rows": {}})
            group["rows"][f"{self.compare} = {label}"] = values

        for (epoch, _, _), data in groups.items():
            yield epoch, data

    def render(self, data, context, epoch = None):
        params = {**context, **self.params}
        directory = self.save_dir
        if epoch is not None:
            directory = directory / f"epoch_{epoch}"
        index = data.get("index")
        if "variant" in data:
            directory = directory / data["variant"]
            index = f"{index}_{data['variant']}"
        params["save_dir"] = directory
        paths = Renderer.draw(self.renderer, data, params, provider = self.provider)
        if self.paths is not None and paths:
            if epoch != self.epoch:
                self.paths.clear()
                self.epoch = epoch
            self.paths[index] = paths
