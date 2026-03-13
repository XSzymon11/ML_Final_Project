from __future__ import annotations

from pathlib import Path
import yaml


def load_cfg(ds: str) -> dict:
    cfg_path = Path("/opt/airflow/include/config") / f"{ds}.yaml"
    return yaml.safe_load(cfg_path.read_text(encoding="utf-8"))


def ensure_dirs(*paths: Path) -> None:
    for p in paths:
        p.mkdir(parents=True, exist_ok=True)


def _validate_csv_schema(csv_path: Path, required_columns: list[str], ds_name: str) -> None:
    import pandas as pd

    df_head = pd.read_csv(csv_path, nrows=1)
    missing = [c for c in required_columns if c not in df_head.columns]
    if missing:
        raise ValueError(f"[{ds_name}] Brak wymaganych kolumn w CSV: {missing}")


def ingest_tabular() -> dict:
    from kaggle.api.kaggle_api_extended import KaggleApi

    cfg = load_cfg("tabular")
    raw_dir = Path("/opt/airflow/data/tabular/raw")
    ensure_dirs(raw_dir)

    api = KaggleApi()
    api.authenticate()

    api.dataset_download_file(
        cfg["kaggle"]["dataset"],
        cfg["kaggle"]["file"],
        path=str(raw_dir),
        force=True,
    )

    zip_path = raw_dir / (cfg["kaggle"]["file"] + ".zip")
    if zip_path.exists():
        import zipfile

        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(raw_dir)

    csv_path = raw_dir / cfg["kaggle"]["file"]
    if not csv_path.exists():
        raise FileNotFoundError(f"Nie znaleziono {csv_path} po pobraniu z Kaggle.")

    required = cfg.get("schema", {}).get("required_columns", [])
    if required:
        _validate_csv_schema(csv_path, required, ds_name="tabular")

    return {"raw_csv": str(csv_path)}


def ingest_big() -> dict:
    from kaggle.api.kaggle_api_extended import KaggleApi

    cfg = load_cfg("big")
    raw_dir = Path("/opt/airflow/data/big/raw")
    ensure_dirs(raw_dir)

    api = KaggleApi()
    api.authenticate()

    api.dataset_download_file(
        cfg["kaggle"]["dataset"],
        cfg["kaggle"]["file"],
        path=str(raw_dir),
        force=True,
    )

    zip_path = raw_dir / (cfg["kaggle"]["file"] + ".zip")
    if zip_path.exists():
        import zipfile

        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(raw_dir)

    csv_path = raw_dir / cfg["kaggle"]["file"]
    if not csv_path.exists():
        raise FileNotFoundError(f"Nie znaleziono {csv_path} po pobraniu z Kaggle.")

    required = cfg.get("schema", {}).get("required_columns", [])
    if required:
        _validate_csv_schema(csv_path, required, ds_name="big")

    return {"raw_csv": str(csv_path)}


def ingest_images() -> dict:
    import os
    import time
    import random
    from pathlib import Path

    import pandas as pd
    from datasets import load_dataset
    from huggingface_hub.utils import HfHubHTTPError

    cfg = load_cfg("images")

    raw_dir = Path(cfg["paths"]["raw_dir"])
    out_dir = Path(cfg["paths"]["out_dir"])
    ensure_dirs(raw_dir, out_dir)

    src = cfg.get("source", {})
    hf_repo = src["hf_repo"]
    split_train = src.get("split", "train")
    image_col = src.get("hf_image_col", "image")
    label_col = src.get("hf_label_col", "label")

    ingest_cfg = cfg.get("ingest", {})
    max_items = int(ingest_cfg.get("max_items", 1100))
    streaming = bool(ingest_cfg.get("streaming", True))
    throttle_s = float(ingest_cfg.get("throttle_s", 0.35))
    max_workers = int(ingest_cfg.get("max_workers", 1))
    max_retries_429 = int(ingest_cfg.get("max_retries_429", 8))

    hf_cache_base = out_dir / ".hf_cache"
    ensure_dirs(hf_cache_base, hf_cache_base / "hub", hf_cache_base / "datasets", hf_cache_base / "transformers")
    os.environ["HF_HOME"] = str(hf_cache_base)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(hf_cache_base / "hub")
    os.environ["HF_DATASETS_CACHE"] = str(hf_cache_base / "datasets")
    os.environ["TRANSFORMERS_CACHE"] = str(hf_cache_base / "transformers")

    hf_token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")

    def _load(split_name: str):
        kwargs = {"split": split_name, "streaming": streaming}
        if hf_token:
            try:
                return load_dataset(hf_repo, token=hf_token, **kwargs)
            except TypeError:
                return load_dataset(hf_repo, use_auth_token=hf_token, **kwargs)
        return load_dataset(hf_repo, **kwargs)

    label2id: dict[str, int] = {}
    next_id = 0

    def _normalize_label(ds, y):
        nonlocal next_id

        try:
            feat = getattr(ds, "features", {}).get(label_col)
            if feat is not None and hasattr(feat, "str2int") and isinstance(y, str):
                return int(feat.str2int(y)), str(y)
            if feat is not None and hasattr(feat, "int2str") and isinstance(y, int):
                return int(y), str(feat.int2str(int(y)))
        except Exception:
            pass

        if isinstance(y, str):
            if y not in label2id:
                label2id[y] = next_id
                next_id += 1
            return int(label2id[y]), y

        return int(y), None

    def _save_image(img_obj, out_path: Path) -> None:
        if hasattr(img_obj, "save"):
            img_obj.save(out_path)
            return
        if isinstance(img_obj, dict):
            b = img_obj.get("bytes", None)
            if b is not None:
                out_path.write_bytes(b)
                return
            p = img_obj.get("path", None)
            if p and Path(p).exists():
                import shutil
                shutil.copy(p, out_path)
                return
        raise ValueError(f"Nieobsługiwany format obrazu: {type(img_obj)}")

    ds = _load(split_train)

    split_out = raw_dir / split_train
    ensure_dirs(split_out)

    rows: list[dict] = []

    it = iter(ds)
    for i in range(max_items):
        if throttle_s > 0:
            time.sleep(throttle_s)

        rec = next(it)

        if image_col not in rec:
            raise ValueError(f"Brak kolumny '{image_col}'. Dostępne: {list(rec.keys())}")
        if label_col not in rec:
            raise ValueError(f"Brak kolumny '{label_col}'. Dostępne: {list(rec.keys())}")

        fname = f"{split_train}_{i:06d}.png"
        fpath = split_out / fname

        attempts = 0
        while True:
            try:
                _save_image(rec[image_col], fpath)
                break
            except HfHubHTTPError as e:
                if getattr(e.response, "status_code", None) == 429 and attempts < max_retries_429:
                    attempts += 1
                    sleep_s = min(60.0, (2**attempts) * 0.5) + random.random() * 0.3
                    time.sleep(sleep_s)
                    continue
                raise

        y_id, y_name = _normalize_label(ds, rec[label_col])

        rows.append(
            {
                "path": str(fpath),
                "label": y_id,
                "label_name": y_name,
                "split": split_train,
            }
        )

    if not rows:
        raise RuntimeError("Nie pobrano żadnych obrazów z HF.")

    manifest_path = out_dir / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest_path, index=False)

    return {"manifest_csv": str(manifest_path), "raw_dir": str(raw_dir), "count": len(rows)}