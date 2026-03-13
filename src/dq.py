from __future__ import annotations

from pathlib import Path
import json
import yaml
import pandas as pd
import great_expectations as gx


def load_cfg(ds: str) -> dict:
    cfg_path = Path("/opt/airflow/include/config") / f"{ds}.yaml"
    return yaml.safe_load(cfg_path.read_text(encoding="utf-8"))


def _get_validator_from_df(df: pd.DataFrame, suite_name: str):
    context = gx.get_context(mode="ephemeral")

    ds_mgr = getattr(context, "data_sources", None) or getattr(context, "sources", None)
    if ds_mgr is None:
        raise AttributeError("GX context nie ma ani `data_sources` ani `sources`.")

    datasource = ds_mgr.add_pandas(name="pandas")
    asset = datasource.add_dataframe_asset(name="df_asset")
    batch_def = asset.add_batch_definition_whole_dataframe("whole_df")
    batch = batch_def.get_batch(batch_parameters={"dataframe": df})

    suite = gx.ExpectationSuite(name=suite_name)
    validator = context.get_validator(batch=batch, expectation_suite=suite)
    return validator


def _write_result(out_path: Path, result) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = result.to_json_dict() if hasattr(result, "to_json_dict") else result
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def run_ge_suite_tabular(raw_csv: str) -> dict:
    cfg = load_cfg("tabular")
    df = pd.read_csv(raw_csv)

    required = cfg["schema"]["required_columns"]
    target = cfg["schema"]["target"]

    quality = cfg.get("quality") or cfg.get("dq") or {}
    max_missing = float(quality.get("max_missing_ratio", 0.25))

    key_cols = []
    if "key" in quality and quality["key"]:
        key_cols = [quality["key"]]
    else:
        key_cols = cfg.get("schema", {}).get("key_columns", []) or []

    numeric_ranges = quality.get("numeric_ranges", {})

    v = _get_validator_from_df(df, suite_name="tabular_suite")

    for c in required:
        v.expect_column_to_exist(c)

    if len(key_cols) == 1:
        v.expect_column_values_to_be_unique(key_cols[0])
    elif len(key_cols) > 1:
        v.expect_compound_columns_to_be_unique(key_cols)

    v.expect_column_values_to_not_be_null(target)

    for c in df.columns:
        v.expect_column_values_to_not_be_null(c, mostly=1.0 - max_missing)

    for col, bounds in numeric_ranges.items():
        if col in df.columns and isinstance(bounds, (list, tuple)) and len(bounds) == 2:
            min_v, max_v = bounds
            v.expect_column_values_to_be_between(col, min_value=min_v, max_value=max_v)

    result = v.validate()

    out = Path("/opt/airflow/reports") / "dq_tabular.json"
    _write_result(out, result)
    return {"dq_json": str(out), "success": bool(result.success)}


def run_ge_suite_big(raw_csv: str) -> dict:
    cfg = load_cfg("big")
    df = pd.read_csv(raw_csv, nrows=200_000)

    required = cfg["schema"]["required_columns"]
    target = cfg["schema"]["target"]

    quality = cfg.get("quality") or cfg.get("dq") or {}
    max_missing = float(quality.get("max_missing_ratio", 0.25))

    v = _get_validator_from_df(df, suite_name="big_suite")

    for c in required:
        v.expect_column_to_exist(c)

    v.expect_column_values_to_not_be_null(target)

    if "amount" in df.columns:
        v.expect_column_values_to_be_between("amount", min_value=0)

    if "type" in df.columns:
        allowed_types = sorted(df["type"].dropna().unique().tolist())
        v.expect_column_values_to_be_in_set("type", allowed_types)

    for c in df.columns:
        v.expect_column_values_to_not_be_null(c, mostly=1.0 - max_missing)

    result = v.validate()

    out = Path("/opt/airflow/reports") / "dq_big.json"
    _write_result(out, result)
    return {"dq_json": str(out), "success": bool(result.success)}


def run_dq_images(manifest_csv: str) -> dict:
    cfg = load_cfg("images")

    dq_cfg = cfg.get("dq", {}) or {}
    quality_cfg = cfg.get("quality", {}) or {}

    allowed_ext = set([e.lower() for e in dq_cfg.get("allowed_ext", [".jpg", ".jpeg", ".png"])])
    min_images = int(dq_cfg.get("min_images", quality_cfg.get("min_images", 10)))
    max_missing = float(quality_cfg.get("max_missing_ratio", 0.01))

    df = pd.read_csv(manifest_csv)

    if "path" not in df.columns or "label" not in df.columns:
        raise KeyError("manifest musi mieć kolumny: path,label")

    missing_path_ratio = float(df["path"].isna().mean())
    missing_label_ratio = float(df["label"].isna().mean())
    if missing_path_ratio > max_missing:
        raise ValueError(f"[images] missing_path_ratio={missing_path_ratio:.4f} > {max_missing}")
    if missing_label_ratio > max_missing:
        raise ValueError(f"[images] missing_label_ratio={missing_label_ratio:.4f} > {max_missing}")

    path_series = df["path"].astype(str)

    exists = path_series.map(lambda p: Path(p).exists())
    exists_ratio = float(exists.mean()) if len(exists) else 0.0
    if exists_ratio < 1.0 - max_missing:
        raise ValueError(f"[images] exists_ratio={exists_ratio:.4f} < {1.0 - max_missing}")

    ext_ok = path_series.map(lambda p: Path(p).suffix.lower() in allowed_ext)
    ext_ok_ratio = float(ext_ok.mean()) if len(ext_ok) else 0.0
    if ext_ok_ratio < 1.0 - max_missing:
        raise ValueError(f"[images] ext_ok_ratio={ext_ok_ratio:.4f} < {1.0 - max_missing}")

    dup_paths = int(path_series.duplicated().sum())
    if dup_paths > 0:
        raise ValueError(f"[images] znaleziono duplikaty path: {dup_paths}")

    ok_df = df[exists & ext_ok].copy()
    if len(ok_df) < min_images:
        raise ValueError(f"[images] Za mało poprawnych obrazów: {len(ok_df)} < {min_images}")

    label_counts = ok_df["label"].value_counts().to_dict()

    payload = {
        "manifest_csv": str(manifest_csv),
        "rows_total": int(len(df)),
        "rows_ok": int(len(ok_df)),
        "missing_path_ratio": missing_path_ratio,
        "missing_label_ratio": missing_label_ratio,
        "exists_ratio": exists_ratio,
        "ext_ok_ratio": ext_ok_ratio,
        "dup_paths": dup_paths,
        "labels": label_counts,
        "success": True,
    }

    out = Path("/opt/airflow/reports") / "dq_images.json"
    _write_result(out, payload)
    return {"dq_json": str(out), "success": True, **payload}