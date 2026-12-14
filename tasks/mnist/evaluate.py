from pathlib import Path

# 注册 MNIST 数据模块和 SimpleCNN 模型。
import datasets.modules.mnist
import models.classifiers.simple_cnn
from engine.experiment import ClassificationExperiment


def main():
    config_path = Path(__file__).with_name("config.yaml")
    experiment = ClassificationExperiment(config_path)
    results = experiment.evaluate()
    print(f"测试集准确率 {results['accuracy']:.2%}")


if __name__ == "__main__":
    main()
