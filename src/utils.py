import yaml
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def load_models_config():
    with open(ROOT / "configs" / "models.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg["models"]

def load_manifest():
    return pd.read_csv(ROOT / "manifests" / "documents.csv")
