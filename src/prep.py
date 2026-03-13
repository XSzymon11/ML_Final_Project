from __future__ import annotations

from pathlib import Path
import yaml


def load_cfg(ds: str) -> dict:
    cfg_path = Path("/opt/airflow/include/config") / f"{ds}.yaml"
    return yaml.safe_load(cfg_path.read_text(encoding="utf-8"))


def prep_tabular(raw_csv: str) -> str:
    import pandas as pd
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.impute import SimpleImputer
    import pyarrow as pa
    import pyarrow.parquet as pq

    cfg = load_cfg("tabular")
    df = pd.read_csv(raw_csv)

    target = cfg["schema"]["target"]
    y = df[target].astype(str)
    X = df.drop(columns=[target])

    y_bin = y.map(lambda v: 1 if str(v).strip().upper() in ["Y", "1", "TRUE"] else 0)

    cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
    num_cols = [c for c in X.columns if c not in cat_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=[
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
            ]), num_cols),
            ("cat", Pipeline(steps=[
                ("imp", SimpleImputer(strategy="most_frequent")),
                ("oh", OneHotEncoder(handle_unknown="ignore")),
            ]), cat_cols),
        ],
        remainder="drop",
        sparse_threshold=0.3,
    )

    X_proc = preprocessor.fit_transform(X)

    feature_names: list[str] = []
    if num_cols:
        feature_names += num_cols
    if cat_cols:
        oh = preprocessor.named_transformers_["cat"].named_steps["oh"]
        feature_names += oh.get_feature_names_out(cat_cols).tolist()

    X_dense = X_proc.toarray() if hasattr(X_proc, "toarray") else X_proc
    out_df = pd.DataFrame(X_dense, columns=feature_names)
    out_df["target"] = y_bin.values

    out_path = Path("/opt/airflow/data/tabular/clean/clean.parquet")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(out_df)
    pq.write_table(table, out_path)
    return str(out_path)


def prep_images(manifest_csv: str) -> dict:
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from PIL import Image, ImageOps
    import random

    cfg = load_cfg("images")
    df = pd.read_csv(manifest_csv)

    if "path" not in df.columns:
        raise ValueError("manifest.csv musi mieć kolumnę 'path'.")
    if "label" not in df.columns:
        raise ValueError("manifest.csv musi mieć kolumnę 'label' (int).")

    if "split" in df.columns:
        split_l = df["split"].astype(str).str.lower()
        train_mask = split_l.isin(["train", "training"])
        val_mask = split_l.isin(["val", "valid", "validation"])
        if train_mask.any() and val_mask.any():
            train_df = df.loc[train_mask].copy()
            val_df = df.loc[val_mask].copy()
        else:
            strat = df["label"] if df["label"].nunique() > 1 else None
            train_df, val_df = train_test_split(
                df,
                test_size=float(cfg["prep"]["val_ratio"]),
                random_state=int(cfg["prep"]["seed"]),
                shuffle=True,
                stratify=strat,
            )
    else:
        strat = df["label"] if df["label"].nunique() > 1 else None
        train_df, val_df = train_test_split(
            df,
            test_size=float(cfg["prep"]["val_ratio"]),
            random_state=int(cfg["prep"]["seed"]),
            shuffle=True,
            stratify=strat,
        )

    base = Path(cfg["paths"]["out_dir"])
    aug_dir = base / "augmented"
    aug_dir.mkdir(parents=True, exist_ok=True)

    random.seed(int(cfg["prep"]["seed"]))
    aug_rows: list[dict] = []
    sample = train_df.sample(frac=0.2, random_state=int(cfg["prep"]["seed"])) if len(train_df) else train_df

    for _, row in sample.iterrows():
        p = Path(row["path"])
        if not p.exists():
            continue
        img = Image.open(p).convert("RGB")
        img2 = ImageOps.mirror(img)
        out = aug_dir / f"aug_{p.stem}.jpg"
        img2.save(out, format="JPEG", quality=92)

        new_row = row.to_dict()
        new_row["path"] = str(out)
        aug_rows.append(new_row)

    train_out = pd.concat([train_df, pd.DataFrame(aug_rows)], ignore_index=True)

    train_manifest = base / "manifest_train.csv"
    val_manifest = base / "manifest_val.csv"
    train_out.to_csv(train_manifest, index=False)
    val_df.to_csv(val_manifest, index=False)

    return {"train_manifest": str(train_manifest), "val_manifest": str(val_manifest)}


def prep_big(raw_csv: str) -> str:
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    cfg = load_cfg("big")
    prep_cfg = cfg.get("prep", {})

    out_dir = Path(prep_cfg.get("out_dir", "/opt/airflow/data/big/clean/parquet"))
    out_dir.mkdir(parents=True, exist_ok=True)

    amount_col = prep_cfg.get("amount_col", "amount")
    q_level = float(prep_cfg.get("outlier_amount_quantile", 0.995))
    sample_rows = int(prep_cfg.get("sample_rows", 300_000))
    chunksize = int(prep_cfg.get("chunksize", 200_000))
    drop_na_amount = bool(prep_cfg.get("drop_na_amount", True))

    sample = pd.read_csv(raw_csv, nrows=sample_rows)

    if amount_col not in sample.columns:
        raise KeyError(
            f"Brak kolumny '{amount_col}' w big.csv. Dostępne kolumny: {list(sample.columns)}"
        )

    sample_amount = pd.to_numeric(sample[amount_col], errors="coerce")
    if drop_na_amount:
        sample_amount = sample_amount.dropna()

    if sample_amount.empty:
        raise ValueError(
            f"Nie da się policzyć progu outlierów: '{amount_col}' ma same NaN/niepoprawne wartości."
        )

    threshold = sample_amount.quantile(q_level)

    part = 0
    for chunk in pd.read_csv(raw_csv, chunksize=chunksize):
        if amount_col not in chunk.columns:
            raise KeyError(
                f"Brak kolumny '{amount_col}' w chunka (part={part}). "
                f"Dostępne kolumny: {list(chunk.columns)}"
            )

        chunk_amount = pd.to_numeric(chunk[amount_col], errors="coerce")
        if drop_na_amount:
            chunk = chunk.loc[chunk_amount.notna()].copy()
            chunk_amount = chunk_amount.loc[chunk_amount.notna()]

        chunk = chunk.loc[chunk_amount <= threshold].copy()

        if chunk.empty:
            part += 1
            continue

        table = pa.Table.from_pandas(chunk, preserve_index=False)
        pq.write_table(table, out_dir / f"part_{part:04d}.parquet")
        part += 1

    return str(out_dir)