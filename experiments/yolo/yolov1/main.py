from pathlib import Path

from engine import DetectionExperiment


if __name__ == "__main__":
    config_path = Path(__file__).with_name("config.yaml")
    experiment = DetectionExperiment(config_path)
    experiment.execute()
