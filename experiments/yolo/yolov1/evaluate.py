from argparse import ArgumentParser
from pathlib import Path

from engine import DetectionExperiment
from utils.logger import get_logger, log_run_config


def main():
    """
        加载完整的 YOLOv1 权重，在配置指定的数据集上计算检测指标
    """
    parser = ArgumentParser(description = "评估 YOLOv1 检测指标")
    parser.add_argument("--checkpoint", type = Path, help = "指定完整的模型检查点")
    args = parser.parse_args()

    config_path = Path(__file__).with_name("config.yaml")
    experiment = DetectionExperiment(config_path)

    checkpoint_path = args.checkpoint
    if checkpoint_path is None:
        checkpoint_path = config_path.parent / "pretrained" / "best.pt"

    split = experiment.config["data_module"]["test_split"]
    logger = get_logger("evaluate", config_path.parent / "outputs" / "evaluate.log")
    logger.info(f"开始评估，数据划分：{split}")
    log_run_config(logger, experiment.config, experiment.device, checkpoint_path)

    results = experiment.evaluate(checkpoint_path)
    for name, value in results.items():
        logger.info(f"{name}: {value:.4f}")


if __name__ == "__main__":
    main()
