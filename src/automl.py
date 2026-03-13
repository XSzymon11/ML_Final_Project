from __future__ import annotations

from pathlib import Path
import os
from typing import Any


MLRUNS_DIR = Path("/opt/airflow/mlruns")
MODELS_DIR = Path("/opt/airflow/models")
REPORTS_DIR = Path("/opt/airflow/reports")
DATA_DIR = Path("/opt/airflow/data")


def _mlflow_setup(experiment_name: str) -> str:
    import mlflow
    from mlflow.tracking import MlflowClient

    MLRUNS_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"file:{MLRUNS_DIR.as_posix()}")

    client = MlflowClient()
    exp = client.get_experiment_by_name(experiment_name)
    if exp is None:
        try:
            exp_id = client.create_experiment(experiment_name)
        except Exception:
            exp = client.get_experiment_by_name(experiment_name)
            if exp is None:
                raise
            exp_id = exp.experiment_id
    else:
        exp_id = exp.experiment_id

    return str(exp_id)


def ensure_automl_inputs() -> dict[str, str]:
    tab = DATA_DIR / "tabular" / "clean" / "clean.parquet"
    img_train = DATA_DIR / "images" / "manifest_train.csv"
    img_val = DATA_DIR / "images" / "manifest_val.csv"

    candidates = [
        DATA_DIR / "big" / "clean" / "parquet",
        DATA_DIR / "big" / "prep",
    ]
    big_ok = next((p for p in candidates if p.exists()), None)

    missing: list[str] = []
    for p in [tab, img_train, img_val]:
        if not p.exists():
            missing.append(str(p))
    if big_ok is None:
        missing.append("big: /opt/airflow/data/big/clean/parquet OR /opt/airflow/data/big/prep")

    if missing:
        raise FileNotFoundError(
            "Brak artefaktów z DAG#1 (ingest_eda_prep). Missing:\n" + "\n".join(missing)
        )

    return {
        "tabular": str(tab),
        "images_train": str(img_train),
        "images_val": str(img_val),
        "big": str(big_ok),
    }

def train_tabular_model(model_name: str, clean_path: str) -> dict[str, Any]:
    import mlflow
    import pandas as pd
    import numpy as np
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neural_network import MLPClassifier
    import xgboost as xgb
    import joblib

    exp_id = _mlflow_setup("automl_tabular")

    df = pd.read_parquet(clean_path)
    if "target" not in df.columns:
        raise KeyError("Tabular clean.parquet musi mieć kolumnę 'target'.")

    y = df["target"].astype(int).values
    X = df.drop(columns=["target"]).values

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y if len(np.unique(y)) > 1 else None,
    )

    with mlflow.start_run(run_name=model_name, experiment_id=exp_id) as run:
        mlflow.log_param("model_name", model_name)
        mlflow.log_param("dataset", "tabular")
        mlflow.log_param("n_rows", int(len(df)))
        mlflow.log_param("n_cols", int(df.shape[1] - 1))

        if model_name == "logreg":
            model = Pipeline(
                steps=[
                    ("scaler", StandardScaler(with_mean=False)),
                    ("clf", LogisticRegression(max_iter=400, n_jobs=1)),
                ]
            )
        elif model_name == "rf":
            model = RandomForestClassifier(
                n_estimators=300, random_state=42, n_jobs=-1, class_weight="balanced_subsample"
            )
        elif model_name == "xgb":
            model = xgb.XGBClassifier(
                n_estimators=500,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="logloss",
                tree_method="hist",
                random_state=42,
            )
        elif model_name == "mlp":
            model = Pipeline(
                steps=[
                    ("scaler", StandardScaler(with_mean=False)),
                    ("clf", MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=60, random_state=42)),
                ]
            )
        else:
            raise ValueError(f"Nieznany model_name={model_name}")

        model.fit(X_train, y_train)
        p = (
            model.predict_proba(X_val)[:, 1]
            if hasattr(model, "predict_proba")
            else model.decision_function(X_val)
        )
        roc = float(roc_auc_score(y_val, p))
        mlflow.log_metric("roc_auc", roc)

        out_dir = MODELS_DIR / "tabular"
        out_dir.mkdir(parents=True, exist_ok=True)
        model_path = out_dir / f"{model_name}.pkl"
        joblib.dump(model, model_path)
        mlflow.log_artifact(str(model_path), artifact_path="model")

        return {
            "ds": "tabular",
            "model": model_name,
            "metric": roc,
            "metric_key": "roc_auc",
            "run_id": run.info.run_id,
            "model_path": str(model_path),
        }

def train_big_model(model_name: str, big_path: str) -> dict[str, Any]:
    import mlflow
    import dask.dataframe as dd
    from dask.distributed import LocalCluster, Client
    from sklearn.metrics import roc_auc_score
    import xgboost.dask as dxgb

    exp_id = _mlflow_setup("automl_big")

    target = os.getenv("BIG_TARGET", "isFraud")
    big_path = Path(big_path)

    n_workers = int(os.getenv("BIG_N_WORKERS", "1"))
    threads = int(os.getenv("BIG_THREADS", "4"))
    mem_limit = os.getenv("BIG_MEM_LIMIT", "2GB")
    sample_frac = float(os.getenv("BIG_SAMPLE_FRAC", "0.05"))

    cluster = LocalCluster(
        n_workers=n_workers,
        threads_per_worker=threads,
        processes=False,
        memory_limit=mem_limit,
        dashboard_address=None,
    )
    client = Client(cluster)

    try:
        df = dd.read_parquet(str(big_path))
        if target not in df.columns:
            raise KeyError(f"Big parquet musi mieć target={target}.")

        if 0 < sample_frac < 1:
            df = df.sample(frac=sample_frac, random_state=42)

        cat_cols: list[str] = []
        if "type" in df.columns:
            cat_cols.append("type")

        for c, dt in df.dtypes.items():
            if c == target:
                continue
            if str(dt) in ("object", "string") and c not in cat_cols:
                cat_cols.append(c)

        if cat_cols:
            for c in cat_cols:
                df[c] = df[c].astype("category")
            df = df.categorize(columns=cat_cols)

        train_df, val_df = df.random_split([0.8, 0.2], random_state=42)

        y_train = train_df[target].astype("int64")
        y_val = val_df[target].astype("int64")
        X_train = train_df.drop(columns=[target])
        X_val = val_df.drop(columns=[target])

        if cat_cols:
            for c in cat_cols:
                X_train[c] = X_train[c].cat.codes
                X_val[c] = X_val[c].cat.codes
                X_train[c] = X_train[c].mask(X_train[c] < 0, 0)
                X_val[c] = X_val[c].mask(X_val[c] < 0, 0)

        X_train = X_train.fillna(0)
        X_val = X_val.fillna(0)

        def _nrounds(default: int, env_key: str) -> int:
            return int(os.getenv(env_key, str(default)))

        if model_name == "xgb_dask_small":
            params = {
                "objective": "binary:logistic",
                "eval_metric": "logloss",
                "max_depth": 4,
                "eta": 0.12,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "tree_method": "hist",
                "booster": "gbtree",
            }
            n_rounds = _nrounds(40, "BIG_N_ROUNDS_SMALL")

        elif model_name == "xgb_dask_medium":
            params = {
                "objective": "binary:logistic",
                "eval_metric": "logloss",
                "max_depth": 7,
                "eta": 0.06,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "tree_method": "hist",
                "booster": "gbtree",
            }
            n_rounds = _nrounds(80, "BIG_N_ROUNDS_MEDIUM")

        elif model_name == "xgb_dask_dart":
            params = {
                "objective": "binary:logistic",
                "eval_metric": "logloss",
                "max_depth": 6,
                "eta": 0.06,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "tree_method": "hist",
                "booster": "dart",
                "sample_type": "uniform",
                "normalize_type": "tree",
                "rate_drop": 0.1,
                "skip_drop": 0.5,
            }
            n_rounds = _nrounds(80, "BIG_N_ROUNDS_DART")

        else:
            raise ValueError(f"Nieznany model_name={model_name}")

        with mlflow.start_run(run_name=model_name, experiment_id=exp_id) as run:
            mlflow.log_param("model_name", model_name)
            mlflow.log_param("dataset", "big")
            mlflow.log_param("n_rounds", n_rounds)
            mlflow.log_param("sample_frac", sample_frac)
            mlflow.log_params({f"xgb_{k}": v for k, v in params.items()})

            dtrain = dxgb.DaskDMatrix(client, X_train, y_train)
            dval = dxgb.DaskDMatrix(client, X_val, y_val)

            out = dxgb.train(
                client,
                params,
                dtrain,
                num_boost_round=n_rounds,
                evals=[(dval, "val")],
            )
            booster = out["booster"]

            pred = dxgb.predict(client, booster, dval).compute()
            y_true = y_val.compute().values
            roc = float(roc_auc_score(y_true, pred))
            mlflow.log_metric("roc_auc", roc)

            out_dir = MODELS_DIR / "big"
            out_dir.mkdir(parents=True, exist_ok=True)
            model_path = out_dir / f"{model_name}.json"
            booster.save_model(str(model_path))
            mlflow.log_artifact(str(model_path), artifact_path="model")

            return {
                "ds": "big",
                "model": model_name,
                "metric": roc,
                "metric_key": "roc_auc",
                "run_id": run.info.run_id,
                "model_path": str(model_path),
            }

    finally:
        try:
            client.close()
        finally:
            cluster.close()

def train_image_classifier(model_name: str, train_manifest: str, val_manifest: str) -> dict[str, Any]:
    import mlflow
    import pandas as pd
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    from PIL import Image
    import torchvision
    from torchvision import transforms
    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        balanced_accuracy_score,
        confusion_matrix,
        classification_report,
    )

    exp_id = _mlflow_setup("automl_images")

    torch.set_num_threads(int(os.getenv("TORCH_NUM_THREADS", "1")))
    torch.set_num_interop_threads(int(os.getenv("TORCH_NUM_INTEROP_THREADS", "1")))

    df_train = pd.read_csv(train_manifest)
    df_val = pd.read_csv(val_manifest)

    max_train = int(os.getenv("IMG_MAX_TRAIN", "800"))
    max_val = int(os.getenv("IMG_MAX_VAL", "200"))
    epochs = int(os.getenv("IMG_EPOCHS", "5"))
    batch_size = int(os.getenv("IMG_BS", "4"))
    img_size = int(os.getenv("IMG_SIZE", "224"))
    lr_head = float(os.getenv("IMG_LR_HEAD", "1e-3"))

    df_train = df_train.head(max_train).copy()
    df_val = df_val.head(max_val).copy()

    if "path" not in df_train.columns or "label" not in df_train.columns:
        raise ValueError("train_manifest musi mieć kolumny: path, label")
    if "path" not in df_val.columns or "label" not in df_val.columns:
        raise ValueError("val_manifest musi mieć kolumny: path, label")

    n_classes = int(max(df_train["label"].max(), df_val["label"].max()) + 1)

    tfm = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    class ImgClsDataset(Dataset):
        def __init__(self, df: pd.DataFrame):
            self.df = df.reset_index(drop=True)

        def __len__(self) -> int:
            return len(self.df)

        def __getitem__(self, idx: int):
            row = self.df.iloc[idx]
            img = Image.open(row["path"]).convert("RGB")
            x = tfm(img)
            y = int(row["label"])
            return x, y

    train_loader = DataLoader(
        ImgClsDataset(df_train),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        persistent_workers=False,
    )
    val_loader = DataLoader(
        ImgClsDataset(df_val),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        persistent_workers=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _build_model(name: str) -> nn.Module:
        if name == "resnet18":
            m = torchvision.models.resnet18(weights="DEFAULT")
            for p in m.parameters():
                p.requires_grad = False
            m.fc = nn.Linear(m.fc.in_features, n_classes)
            return m

        if name == "mobilenet_v3_small":
            m = torchvision.models.mobilenet_v3_small(weights="DEFAULT")
            for p in m.parameters():
                p.requires_grad = False
            in_f = m.classifier[-1].in_features
            m.classifier[-1] = nn.Linear(in_f, n_classes)
            return m

        if name == "efficientnet_b0":
            m = torchvision.models.efficientnet_b0(weights="DEFAULT")
            for p in m.parameters():
                p.requires_grad = False
            in_f = m.classifier[-1].in_features
            m.classifier[-1] = nn.Linear(in_f, n_classes)
            return m

        raise ValueError(f"Nieznany model_name={name}")

    model = _build_model(model_name).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr_head)

    with mlflow.start_run(run_name=model_name, experiment_id=exp_id) as run:
        mlflow.log_param("model_name", model_name)
        mlflow.log_param("dataset", "images")
        mlflow.log_param("epochs", epochs)
        mlflow.log_param("batch_size", batch_size)
        mlflow.log_param("img_size", img_size)
        mlflow.log_param("n_classes", n_classes)
        mlflow.log_param("max_train", max_train)
        mlflow.log_param("max_val", max_val)
        mlflow.log_param("lr_head", lr_head)

        model.train()
        for ep in range(epochs):
            total_loss = 0.0
            steps = 0
            for xb, yb in train_loader:
                xb = xb.to(device)
                yb = yb.to(device)

                logits = model(xb)
                loss = criterion(logits, yb)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

                total_loss += float(loss.detach().cpu())
                steps += 1

            mlflow.log_metric("train_loss", total_loss / max(1, steps), step=ep)

        model.eval()
        y_true: list[int] = []
        y_pred: list[int] = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                logits = model(xb)
                pred = torch.argmax(logits, dim=1).detach().cpu().numpy().tolist()
                y_pred.extend(pred)
                y_true.extend([int(x) for x in yb.numpy().tolist()])

        acc = float(accuracy_score(y_true, y_pred))
        f1m = float(f1_score(y_true, y_pred, average="macro"))
        f1w = float(f1_score(y_true, y_pred, average="weighted"))
        bacc = float(balanced_accuracy_score(y_true, y_pred))

        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_macro", f1m)
        mlflow.log_metric("f1_weighted", f1w)
        mlflow.log_metric("balanced_accuracy", bacc)

        cm = confusion_matrix(y_true, y_pred)
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        cm_path = REPORTS_DIR / f"cm_{model_name}.png"
        try:
            import matplotlib.pyplot as plt

            plt.figure()
            plt.imshow(cm)
            plt.title(f"Confusion matrix — {model_name}")
            plt.xlabel("pred")
            plt.ylabel("true")
            plt.colorbar()
            plt.tight_layout()
            plt.savefig(cm_path)
            plt.close()
            mlflow.log_artifact(str(cm_path), artifact_path="eval")
        except Exception:
            pass

        rep = classification_report(y_true, y_pred, digits=4)
        rep_path = REPORTS_DIR / f"classification_report_{model_name}.txt"
        rep_path.write_text(rep, encoding="utf-8")
        mlflow.log_artifact(str(rep_path), artifact_path="eval")

        out_dir = MODELS_DIR / "images"
        out_dir.mkdir(parents=True, exist_ok=True)
        model_path = out_dir / f"{model_name}.pt"
        torch.save(model.state_dict(), model_path)
        mlflow.log_artifact(str(model_path), artifact_path="model")

        return {
            "ds": "images",
            "model": model_name,
            "metric": acc,
            "metric_key": "accuracy",
            "run_id": run.info.run_id,
            "model_path": str(model_path),
        }

def select_top3_and_write_md(dataset: str, runs: list[dict[str, Any]], metric_key: str) -> dict[str, Any]:
    import pandas as pd

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_md = REPORTS_DIR / f"models_results_{dataset}.md"
    out_html = REPORTS_DIR / f"models_results_{dataset}.html"

    good = [r for r in runs if r and r.get("metric_key") == metric_key and r.get("metric") is not None]
    good = sorted(good, key=lambda r: float(r["metric"]), reverse=True)[:3]

    lines = [
        f"### {dataset} — TOP-3 po **{metric_key}**",
        "",
        "| rank | model | metric | run_id | artifact |",
        "|---:|---|---:|---|---|",
    ]
    for i, r in enumerate(good, start=1):
        try:
            metric_val = float(r["metric"])
            metric_str = f"{metric_val:.6f}"
        except Exception:
            metric_str = str(r["metric"])
        lines.append(
            f"| {i} | {r.get('model','')} | {metric_str} | {r.get('run_id','')} | {r.get('model_path','')} |"
        )

    if len(good) < 3:
        lines.append("")
        lines.append(
            f"> Uwaga: dostępnych wyników: {len(good)} (żeby mieć TOP-3, uruchom co najmniej 3 modele dla tego zbioru)."
        )

    md = "\n".join(lines)
    out_md.write_text(md, encoding="utf-8")

    try:
        df = pd.DataFrame(good)
        if not df.empty:
            keep_cols = ["model", "metric", "metric_key", "run_id", "model_path"]
            df = df[[c for c in keep_cols if c in df.columns]]
            html = f"<h3>{dataset} — TOP-3 po {metric_key}</h3>\n" + df.to_html(index=False)
        else:
            html = f"<h3>{dataset} — TOP-3 po {metric_key}</h3><p>Brak wyników.</p>"
        out_html.write_text(html, encoding="utf-8")
    except Exception:
        pass

    return {
        "dataset": dataset,
        "top3": good,
        "md": md,
        "md_path": str(out_md),
        "html_path": str(out_html),
    }