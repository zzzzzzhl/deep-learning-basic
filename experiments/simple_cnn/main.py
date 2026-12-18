from pathlib import Path

from engine import ClassificationExperiment


if __name__ == "__main__":
    config_path = Path(__file__).with_name("config.yaml")
    experiment = ClassificationExperiment(config_path)
    experiment.execute()
