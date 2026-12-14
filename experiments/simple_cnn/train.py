from pathlib import Path

from engine import ClassificationExperiment


def main():
    config_path = Path(__file__).with_name("config.yaml")
    ClassificationExperiment(config_path).run()

if __name__ == "__main__":
    main()
