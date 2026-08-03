from pathlib import Path

import yaml


def load_config(config_path):
    path = Path(config_path)
    if not path.is_absolute():
        project_root = Path(__file__).resolve().parents[1]
        path = project_root / path

    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if config is None:
        raise ValueError(f"Configuration file is empty: {path}")
    if not isinstance(config, dict):
        raise TypeError(f"Configuration file must define a mapping: {path}")

    return config
