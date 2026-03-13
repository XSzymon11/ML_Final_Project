from __future__ import annotations
from pathlib import Path
import yaml

CFG_DIR = Path("/opt/airflow/include/config")
DATA_DIR = Path("/opt/airflow/data")
REPORTS_DIR = Path("/opt/airflow/reports")

def load_cfg(ds: str) -> dict:
    p = CFG_DIR / f"{ds}.yaml"
    if not p.exists():
        raise FileNotFoundError(f"Brak config: {p}")
    return yaml.safe_load(p.read_text(encoding="utf-8"))

def raw_dir(ds: str) -> Path:
    return DATA_DIR / "raw" / ds

def processed_dir(ds: str) -> Path:
    return DATA_DIR / "processed" / ds

def reports_dir(kind: str) -> Path:
    return REPORTS_DIR / kind
