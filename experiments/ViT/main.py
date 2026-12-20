from pathlib import Path

from engine import Experiment


if __name__ == "__main__":
    config_path = Path(__file__).with_name("config.yaml")
    experiment = Experiment(config_path)
    experiment.execute()
