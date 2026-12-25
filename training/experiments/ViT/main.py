import argparse
import os
import sys
from pathlib import Path


EXPERIMENT_DIR = Path(__file__).resolve().parent
TRAINING_DIR = EXPERIMENT_DIR.parents[1]


def main():
    parser = argparse.ArgumentParser(
        description = "命令行参数默认覆盖 config.yaml 中的对应项，指定 true 时改用分类预设。",
        argument_default = argparse.SUPPRESS
    )
    parser.add_argument("use_args", nargs = "?", type = str.lower, choices = ["true", "false"],
                        default = "false", help = "true 使用分类预设，false 或省略时使用 config.yaml")
    parser.add_argument("--model")
    parser.add_argument("--dataset")
    parser.add_argument("--optimizer")
    parser.add_argument("--learning_rate", type = float)
    parser.add_argument("--epochs", type = int)
    parser.add_argument("--batch_size", type = int)
    args = parser.parse_args()

    from engine import Experiment

    if args.use_args == "true":
        preset = argparse.Namespace(
            directory = EXPERIMENT_DIR, model = "ViTSmall16", dataset = "cifar100",
            optimizer = "AdamW", learning_rate = 0.0003, epochs = 100, batch_size = 64
        )
        vars(preset).update(vars(args))
        Experiment(args = preset).execute()
    else:
        Experiment(EXPERIMENT_DIR / "config.yaml", args = args).execute()


if __name__ == "__main__":
    # 直接运行时，框架导入和 YAML 的相对路径以 training 为基准。
    sys.path.insert(0, str(TRAINING_DIR))
    os.chdir(TRAINING_DIR)
    main()
