"""Configuration loading."""
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | Path = "config.yaml") -> dict:
    """Load config.yaml and resolve data paths relative to the project root."""
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for key in ("raw_dir", "interim_dir", "instances_dir"):
        cfg["paths"][key] = PROJECT_ROOT / cfg["paths"][key]
    return cfg
