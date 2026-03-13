from __future__ import annotations
from pathlib import Path
import json
import subprocess
from datetime import datetime

def ensure_dir(p: str | Path) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p

def now_tag() -> str:
    return datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")

def run(cmd: list[str], cwd: str | None = None) -> None:
    # stdout/stderr lecą do logów taska w Airflow
    subprocess.run(cmd, cwd=cwd, check=True)

def write_json(path: str | Path, obj: dict) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    return str(path)
