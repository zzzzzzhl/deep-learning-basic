from pathlib import Path

from engine import ClassificationExperiment


def main():
    config_path = Path(__file__).with_name("config.yaml")
    experiment = ClassificationExperiment(config_path)
    results = experiment.evaluate()
    for name, value in results.items():
        print(f"{name}: {value:.4f}")


if __name__ == "__main__":
    main()
