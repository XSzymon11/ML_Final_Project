from __future__ import annotations

from pathlib import Path
import os
from typing import Any

MLRUNS_DIR = Path("/opt/airflow/mlruns")
MODELS_DIR = Path("/opt/airflow/models")
REPORTS_DIR = Path("/opt/airflow/reports")


def _mlflow_setup(experiment_name: str) -> str:
    """
    Bezpieczne przy równoległych startach:
    - nie robimy mlflow.set_experiment() (race),
    - bierzemy/zakładamy eksperyment przez klienta i zwracamy experiment_id.
    """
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


# =========================================================
# Shared plots (binary)
# =========================================================
def _plot_binary_eval(y_true, y_score, out_dir: Path, prefix: str) -> dict[str, str | float]:
    import numpy as np
    import matplotlib.pyplot as plt
    from sklearn.metrics import (
        roc_auc_score,
        average_precision_score,
        roc_curve,
        precision_recall_curve,
        confusion_matrix,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)

    roc = float(roc_auc_score(y_true, y_score)) if len(set(y_true.tolist())) > 1 else float("nan")
    ap = float(average_precision_score(y_true, y_score)) if len(set(y_true.tolist())) > 1 else float("nan")

    # ROC curve
    roc_png = out_dir / f"{prefix}_roc.png"
    fig = plt.figure()
    if len(set(y_true.tolist())) > 1:
        fpr, tpr, _ = roc_curve(y_true, y_score)
        plt.plot(fpr, tpr)
        plt.xlabel("FPR")
        plt.ylabel("TPR")
        plt.title("ROC")
    else:
        plt.text(0.1, 0.5, "ROC undefined (single class in y_true)")
        plt.axis("off")
    fig.savefig(roc_png, bbox_inches="tight")
    plt.close(fig)

    # PR curve
    pr_png = out_dir / f"{prefix}_pr.png"
    fig = plt.figure()
    if len(set(y_true.tolist())) > 1:
        p, r, _ = precision_recall_curve(y_true, y_score)
        plt.plot(r, p)
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title("PR")
    else:
        plt.text(0.1, 0.5, "PR undefined (single class in y_true)")
        plt.axis("off")
    fig.savefig(pr_png, bbox_inches="tight")
    plt.close(fig)

    # Confusion matrix (threshold 0.5)
    cm_png = out_dir / f"{prefix}_cm.png"
    fig = plt.figure()
    y_pred = (y_score >= 0.5).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    plt.imshow(cm)
    plt.title("Confusion matrix")
    plt.xlabel("pred")
    plt.ylabel("true")
    for (i, j), v in np.ndenumerate(cm):
        plt.text(j, i, str(v), ha="center", va="center")
    fig.savefig(cm_png, bbox_inches="tight")
    plt.close(fig)

    return {
        "roc_auc": roc,
        "avg_precision": ap,
        "roc_png": str(roc_png),
        "pr_png": str(pr_png),
        "cm_png": str(cm_png),
    }


# =========================================================
# TABULAR: partial_fit (A -> B) + compare on B
# =========================================================
def _tabular_split_A_B(clean_path: str, seed: int = 42):
    import pandas as pd
    import numpy as np
    from sklearn.model_selection import train_test_split

    df = pd.read_parquet(clean_path)
    if "target" not in df.columns:
        raise KeyError("Tabular clean.parquet musi mieć kolumnę 'target'.")

    y = df["target"].astype(int)
    X = df.drop(columns=["target"])

    strat = y if len(np.unique(y.values)) > 1 else None
    X_A, X_B, y_A, y_B = train_test_split(
        X,
        y,
        test_size=0.5,
        random_state=seed,
        shuffle=True,
        stratify=strat,
    )
    return (X_A.values, y_A.values), (X_B.values, y_B.values)


def train_tabular_base_50_50(clean_path: str) -> dict[str, Any]:
    """
    Base: trenuj na A, oceniaj na B (50/50).
    Dodatkowo logujemy krzywą log_loss po kolejnych 'passach' po A.
    """
    import mlflow
    import numpy as np
    import joblib
    from sklearn.linear_model import SGDClassifier
    from sklearn.metrics import (
        roc_auc_score,
        average_precision_score,
        accuracy_score,
        f1_score,
        log_loss,
    )
    from sklearn.utils.class_weight import compute_class_weight

    exp_id = _mlflow_setup("retrain_tabular_stage2")
    (X_A, y_A), (X_B, y_B) = _tabular_split_A_B(clean_path, seed=42)

    n_passes = int(os.getenv("TAB_BASE_PASSES", "3"))
    alpha = float(os.getenv("TAB_SGD_ALPHA", "0.0001"))

    # ❌ NIE używamy class_weight="balanced" przy partial_fit
    model = SGDClassifier(
        loss="log_loss",
        alpha=alpha,
        random_state=42,
    )
    classes = np.array([0, 1], dtype=int)

    # ✅ policz wagi klas i zrób sample_weight dla A
    cw = compute_class_weight(class_weight="balanced", classes=classes, y=y_A)
    w0, w1 = float(cw[0]), float(cw[1])
    sw_A = np.where(y_A == 0, w0, w1).astype("float32")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_dir = MODELS_DIR / "retrain" / "tabular"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "tabular_base_sgd.pkl"

    with mlflow.start_run(run_name="tabular_base", experiment_id=exp_id) as run:
        mlflow.log_param("stage", "base")
        mlflow.log_param("split", "A(50%)->eval_on_B(50%)")
        mlflow.log_param("n_passes", n_passes)
        mlflow.log_param("alpha", alpha)
        mlflow.log_param("class_weight_w0", w0)
        mlflow.log_param("class_weight_w1", w1)

        # passes po A
        for i in range(n_passes):
            model.partial_fit(X_A, y_A, classes=classes, sample_weight=sw_A)
            pB = model.predict_proba(X_B)[:, 1]
            mlflow.log_metric("log_loss_B", float(log_loss(y_B, pB, labels=[0, 1])), step=i + 1)

        pB = model.predict_proba(X_B)[:, 1]
        base_metrics = {
            "roc_auc": float(roc_auc_score(y_B, pB)) if len(set(y_B.tolist())) > 1 else float("nan"),
            "avg_precision": float(average_precision_score(y_B, pB)) if len(set(y_B.tolist())) > 1 else float("nan"),
            "accuracy": float(accuracy_score(y_B, (pB >= 0.5).astype(int))),
            "f1": float(f1_score(y_B, (pB >= 0.5).astype(int))),
            "log_loss": float(log_loss(y_B, pB, labels=[0, 1])),
        }
        for k, v in base_metrics.items():
            mlflow.log_metric(f"base_{k}", v)

        arts = _plot_binary_eval(y_B, pB, REPORTS_DIR, prefix="tabular_base")
        for k in ["roc_png", "pr_png", "cm_png"]:
            mlflow.log_artifact(arts[k], artifact_path="eval")

        joblib.dump(model, model_path)
        mlflow.log_artifact(str(model_path), artifact_path="model")

        return {
            "ds": "tabular",
            "stage": "base",
            "run_id": run.info.run_id,
            "model_path": str(model_path),
            "metrics_B": base_metrics,
        }

def continue_tabular_training_50_50(clean_path: str, base_model_path: str) -> dict[str, Any]:
    """
    Incr: wczytaj model z A, dokształć na B.
    Ocena (dla porównania): nadal na B.
    """
    import mlflow
    import numpy as np
    import joblib
    from sklearn.metrics import (
        roc_auc_score,
        average_precision_score,
        accuracy_score,
        f1_score,
        log_loss,
    )
    from sklearn.utils.class_weight import compute_class_weight

    exp_id = _mlflow_setup("retrain_tabular_stage2")
    (X_A, y_A), (X_B, y_B) = _tabular_split_A_B(clean_path, seed=42)

    n_passes = int(os.getenv("TAB_INCR_PASSES", "2"))
    model = joblib.load(base_model_path)
    classes = np.array([0, 1], dtype=int)

    # ✅ sample_weight policzony na B (bo dokształcamy na B)
    cw = compute_class_weight(class_weight="balanced", classes=classes, y=y_B)
    w0, w1 = float(cw[0]), float(cw[1])
    sw_B = np.where(y_B == 0, w0, w1).astype("float32")

    out_dir = MODELS_DIR / "retrain" / "tabular"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "tabular_incr_sgd.pkl"

    with mlflow.start_run(run_name="tabular_incr", experiment_id=exp_id) as run:
        mlflow.log_param("stage", "incr")
        mlflow.log_param("split", "continue_on_B(50%)->eval_on_B(50%)")
        mlflow.log_param("n_passes", n_passes)
        mlflow.log_param("class_weight_w0", w0)
        mlflow.log_param("class_weight_w1", w1)

        for i in range(n_passes):
            model.partial_fit(X_B, y_B, classes=classes, sample_weight=sw_B)
            pB = model.predict_proba(X_B)[:, 1]
            mlflow.log_metric("log_loss_B", float(log_loss(y_B, pB, labels=[0, 1])), step=i + 1)

        pB = model.predict_proba(X_B)[:, 1]
        incr_metrics = {
            "roc_auc": float(roc_auc_score(y_B, pB)) if len(set(y_B.tolist())) > 1 else float("nan"),
            "avg_precision": float(average_precision_score(y_B, pB)) if len(set(y_B.tolist())) > 1 else float("nan"),
            "accuracy": float(accuracy_score(y_B, (pB >= 0.5).astype(int))),
            "f1": float(f1_score(y_B, (pB >= 0.5).astype(int))),
            "log_loss": float(log_loss(y_B, pB, labels=[0, 1])),
        }
        for k, v in incr_metrics.items():
            mlflow.log_metric(f"incr_{k}", v)

        arts = _plot_binary_eval(y_B, pB, REPORTS_DIR, prefix="tabular_incr")
        for k in ["roc_png", "pr_png", "cm_png"]:
            mlflow.log_artifact(arts[k], artifact_path="eval")

        joblib.dump(model, model_path)
        mlflow.log_artifact(str(model_path), artifact_path="model")

        return {
            "ds": "tabular",
            "stage": "incr",
            "run_id": run.info.run_id,
            "model_path": str(model_path),
            "metrics_B": incr_metrics,
        }


def evaluate_tabular_stage2(clean_path: str, base_model_path: str, incr_model_path: str) -> dict[str, Any]:
    import mlflow
    import joblib
    from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, f1_score, log_loss

    exp_id = _mlflow_setup("retrain_tabular_stage2_compare")
    (X_A, y_A), (X_B, y_B) = _tabular_split_A_B(clean_path, seed=42)

    base = joblib.load(base_model_path)
    incr = joblib.load(incr_model_path)

    p0 = base.predict_proba(X_B)[:, 1]
    p1 = incr.predict_proba(X_B)[:, 1]

    def _m(p):
        return {
            "roc_auc": float(roc_auc_score(y_B, p)) if len(set(y_B.tolist())) > 1 else float("nan"),
            "avg_precision": float(average_precision_score(y_B, p)) if len(set(y_B.tolist())) > 1 else float("nan"),
            "accuracy": float(accuracy_score(y_B, (p >= 0.5).astype(int))),
            "f1": float(f1_score(y_B, (p >= 0.5).astype(int))),
            "log_loss": float(log_loss(y_B, p, labels=[0, 1])),
        }

    m0 = _m(p0)
    m1 = _m(p1)

    with mlflow.start_run(run_name="tabular_compare", experiment_id=exp_id) as run:
        mlflow.log_param("split", "A/B=50/50, eval_on_B")
        for k, v in m0.items():
            mlflow.log_metric(f"base_{k}", v)
        for k, v in m1.items():
            mlflow.log_metric(f"incr_{k}", v)
        for k in m0.keys():
            try:
                mlflow.log_metric(f"delta_{k}", float(m1[k]) - float(m0[k]))
            except Exception:
                pass

        arts0 = _plot_binary_eval(y_B, p0, REPORTS_DIR, prefix="tabular_base_compare")
        arts1 = _plot_binary_eval(y_B, p1, REPORTS_DIR, prefix="tabular_incr_compare")
        for k in ["roc_png", "pr_png", "cm_png"]:
            mlflow.log_artifact(arts0[k], artifact_path="eval/base")
            mlflow.log_artifact(arts1[k], artifact_path="eval/incr")

        return {
            "ds": "tabular",
            "run_id": run.info.run_id,
            "eval_split": "B",
            "base": m0,
            "incr": m1,
        }

def _big_prepare_features(df, target: str, cat_cols: list[str]):
    X = df.drop(columns=[target])
    y = df[target].astype("int64")

    if cat_cols:
        for c in cat_cols:
            X[c] = X[c].cat.codes
            X[c] = X[c].mask(X[c] < 0, 0)

    X = X.fillna(0)
    return X, y


def _big_split_A_B(ddf, target: str):
    A, B = ddf.random_split([0.5, 0.5], random_state=42)
    return A, B


def train_big_base_50_50(big_path: str) -> dict[str, Any]:
    import mlflow
    import dask.dataframe as dd
    from dask.distributed import LocalCluster, Client
    import xgboost.dask as dxgb
    from sklearn.metrics import roc_auc_score, average_precision_score, log_loss

    exp_id = _mlflow_setup("retrain_big_stage2")

    target = os.getenv("BIG_TARGET", "isFraud")
    sample_frac = float(os.getenv("BIG_SAMPLE_FRAC_RETRAIN", os.getenv("BIG_SAMPLE_FRAC", "0.05")))

    cluster = LocalCluster(
        n_workers=int(os.getenv("BIG_N_WORKERS", "1")),
        threads_per_worker=int(os.getenv("BIG_THREADS", "4")),
        processes=False,
        memory_limit=os.getenv("BIG_MEM_LIMIT", "2GB"),
        dashboard_address=None,
    )
    client = Client(cluster)

    try:
        ddf = dd.read_parquet(str(big_path))
        if target not in ddf.columns:
            raise KeyError(f"Big parquet musi mieć target={target}.")

        if 0 < sample_frac < 1:
            ddf = ddf.sample(frac=sample_frac, random_state=42)

        cat_cols: list[str] = []
        if "type" in ddf.columns:
            cat_cols.append("type")
        for c, dt in ddf.dtypes.items():
            if c == target:
                continue
            if str(dt) in ("object", "string") and c not in cat_cols:
                cat_cols.append(c)

        if cat_cols:
            for c in cat_cols:
                ddf[c] = ddf[c].astype("category")
            ddf = ddf.categorize(columns=cat_cols)

        A_df, B_df = _big_split_A_B(ddf, target=target)
        X_A, y_A = _big_prepare_features(A_df, target=target, cat_cols=cat_cols)
        X_B, y_B = _big_prepare_features(B_df, target=target, cat_cols=cat_cols)

        params = {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "max_depth": 6,
            "eta": 0.05,
            "tree_method": "hist",
            "booster": "gbtree",
        }
        rounds_A = int(os.getenv("BIG_RETRAIN_ROUNDS_A", "60"))

        out_dir = MODELS_DIR / "retrain" / "big"
        out_dir.mkdir(parents=True, exist_ok=True)
        model_path = out_dir / "big_base_A.json"

        with mlflow.start_run(run_name="big_base", experiment_id=exp_id) as run:
            mlflow.log_param("stage", "base")
            mlflow.log_param("split", "A/B=50/50, eval_on_B")
            mlflow.log_param("sample_frac", sample_frac)
            mlflow.log_param("rounds_A", rounds_A)
            mlflow.log_params({f"xgb_{k}": v for k, v in params.items()})

            dA = dxgb.DaskDMatrix(client, X_A, y_A)
            dB = dxgb.DaskDMatrix(client, X_B, y_B)

            out = dxgb.train(client, params, dA, num_boost_round=rounds_A, evals=[(dB, "B")])
            booster = out["booster"]

            pB = dxgb.predict(client, booster, dB).compute()
            y_true = y_B.compute().values

            roc = float(roc_auc_score(y_true, pB)) if len(set(y_true.tolist())) > 1 else float("nan")
            ap = float(average_precision_score(y_true, pB)) if len(set(y_true.tolist())) > 1 else float("nan")
            ll = float(log_loss(y_true, pB, labels=[0, 1]))

            mlflow.log_metric("base_roc_auc_B", roc)
            mlflow.log_metric("base_avg_precision_B", ap)
            mlflow.log_metric("base_log_loss_B", ll)

            arts = _plot_binary_eval(y_true, pB, REPORTS_DIR, prefix="big_base")
            for k in ["roc_png", "pr_png", "cm_png"]:
                mlflow.log_artifact(arts[k], artifact_path="eval")

            booster.save_model(str(model_path))
            mlflow.log_artifact(str(model_path), artifact_path="model")

            return {
                "ds": "big",
                "stage": "base",
                "run_id": run.info.run_id,
                "model_path": str(model_path),
                "metrics_B": {"roc_auc": roc, "avg_precision": ap, "log_loss": ll},
            }

    finally:
        try:
            client.close()
        finally:
            cluster.close()


def continue_big_training_50_50(big_path: str, base_model_path: str) -> dict[str, Any]:
    import mlflow
    import dask.dataframe as dd
    from dask.distributed import LocalCluster, Client
    import xgboost as xgb
    import xgboost.dask as dxgb
    from sklearn.metrics import roc_auc_score, average_precision_score, log_loss

    exp_id = _mlflow_setup("retrain_big_stage2")

    target = os.getenv("BIG_TARGET", "isFraud")
    sample_frac = float(os.getenv("BIG_SAMPLE_FRAC_RETRAIN", os.getenv("BIG_SAMPLE_FRAC", "0.05")))

    cluster = LocalCluster(
        n_workers=int(os.getenv("BIG_N_WORKERS", "1")),
        threads_per_worker=int(os.getenv("BIG_THREADS", "4")),
        processes=False,
        memory_limit=os.getenv("BIG_MEM_LIMIT", "2GB"),
        dashboard_address=None,
    )
    client = Client(cluster)

    try:
        ddf = dd.read_parquet(str(big_path))
        if target not in ddf.columns:
            raise KeyError(f"Big parquet musi mieć target={target}.")

        if 0 < sample_frac < 1:
            ddf = ddf.sample(frac=sample_frac, random_state=42)

        cat_cols: list[str] = []
        if "type" in ddf.columns:
            cat_cols.append("type")
        for c, dt in ddf.dtypes.items():
            if c == target:
                continue
            if str(dt) in ("object", "string") and c not in cat_cols:
                cat_cols.append(c)

        if cat_cols:
            for c in cat_cols:
                ddf[c] = ddf[c].astype("category")
            ddf = ddf.categorize(columns=cat_cols)

        A_df, B_df = _big_split_A_B(ddf, target=target)
        X_B, y_B = _big_prepare_features(B_df, target=target, cat_cols=cat_cols)

        params = {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "max_depth": 6,
            "eta": 0.05,
            "tree_method": "hist",
            "booster": "gbtree",
        }
        rounds_B = int(os.getenv("BIG_RETRAIN_ROUNDS_B", "40"))

        out_dir = MODELS_DIR / "retrain" / "big"
        out_dir.mkdir(parents=True, exist_ok=True)
        model_path = out_dir / "big_incr_AB.json"

        booster_base = xgb.Booster()
        booster_base.load_model(base_model_path)

        with mlflow.start_run(run_name="big_incr", experiment_id=exp_id) as run:
            mlflow.log_param("stage", "incr")
            mlflow.log_param("split", "continue_on_B(50%)->eval_on_B(50%)")
            mlflow.log_param("sample_frac", sample_frac)
            mlflow.log_param("rounds_B", rounds_B)

            dB = dxgb.DaskDMatrix(client, X_B, y_B)

            out = dxgb.train(
                client,
                params,
                dB,
                num_boost_round=rounds_B,
                xgb_model=booster_base,
                evals=[(dB, "B")],
            )
            booster = out["booster"]

            pB = dxgb.predict(client, booster, dB).compute()
            y_true = y_B.compute().values

            roc = float(roc_auc_score(y_true, pB)) if len(set(y_true.tolist())) > 1 else float("nan")
            ap = float(average_precision_score(y_true, pB)) if len(set(y_true.tolist())) > 1 else float("nan")
            ll = float(log_loss(y_true, pB, labels=[0, 1]))

            mlflow.log_metric("incr_roc_auc_B", roc)
            mlflow.log_metric("incr_avg_precision_B", ap)
            mlflow.log_metric("incr_log_loss_B", ll)

            arts = _plot_binary_eval(y_true, pB, REPORTS_DIR, prefix="big_incr")
            for k in ["roc_png", "pr_png", "cm_png"]:
                mlflow.log_artifact(arts[k], artifact_path="eval")

            booster.save_model(str(model_path))
            mlflow.log_artifact(str(model_path), artifact_path="model")

            return {
                "ds": "big",
                "stage": "incr",
                "run_id": run.info.run_id,
                "model_path": str(model_path),
                "metrics_B": {"roc_auc": roc, "avg_precision": ap, "log_loss": ll},
            }

    finally:
        try:
            client.close()
        finally:
            cluster.close()


def evaluate_big_stage2(big_path: str, base_model_path: str, incr_model_path: str) -> dict[str, Any]:
    import mlflow
    import dask.dataframe as dd
    from dask.distributed import LocalCluster, Client
    import xgboost as xgb
    import xgboost.dask as dxgb
    from sklearn.metrics import roc_auc_score, average_precision_score, log_loss

    exp_id = _mlflow_setup("retrain_big_stage2_compare")
    target = os.getenv("BIG_TARGET", "isFraud")
    sample_frac = float(os.getenv("BIG_SAMPLE_FRAC_RETRAIN", os.getenv("BIG_SAMPLE_FRAC", "0.05")))

    cluster = LocalCluster(
        n_workers=int(os.getenv("BIG_N_WORKERS", "1")),
        threads_per_worker=int(os.getenv("BIG_THREADS", "4")),
        processes=False,
        memory_limit=os.getenv("BIG_MEM_LIMIT", "2GB"),
        dashboard_address=None,
    )
    client = Client(cluster)

    try:
        ddf = dd.read_parquet(str(big_path))
        if target not in ddf.columns:
            raise KeyError(f"Big parquet musi mieć target={target}.")

        if 0 < sample_frac < 1:
            ddf = ddf.sample(frac=sample_frac, random_state=42)

        cat_cols: list[str] = []
        if "type" in ddf.columns:
            cat_cols.append("type")
        for c, dt in ddf.dtypes.items():
            if c == target:
                continue
            if str(dt) in ("object", "string") and c not in cat_cols:
                cat_cols.append(c)

        if cat_cols:
            for c in cat_cols:
                ddf[c] = ddf[c].astype("category")
            ddf = ddf.categorize(columns=cat_cols)

        A_df, B_df = _big_split_A_B(ddf, target=target)
        X_B, y_B = _big_prepare_features(B_df, target=target, cat_cols=cat_cols)
        dB = dxgb.DaskDMatrix(client, X_B, y_B)
        y_true = y_B.compute().values

        b0 = xgb.Booster()
        b0.load_model(base_model_path)
        b1 = xgb.Booster()
        b1.load_model(incr_model_path)

        p0 = dxgb.predict(client, b0, dB).compute()
        p1 = dxgb.predict(client, b1, dB).compute()

        def _m(p):
            roc = float(roc_auc_score(y_true, p)) if len(set(y_true.tolist())) > 1 else float("nan")
            ap = float(average_precision_score(y_true, p)) if len(set(y_true.tolist())) > 1 else float("nan")
            ll = float(log_loss(y_true, p, labels=[0, 1]))
            return {"roc_auc": roc, "avg_precision": ap, "log_loss": ll}

        m0 = _m(p0)
        m1 = _m(p1)

        with mlflow.start_run(run_name="big_compare", experiment_id=exp_id) as run:
            mlflow.log_param("split", "A/B=50/50, eval_on_B")
            for k, v in m0.items():
                mlflow.log_metric(f"base_{k}", v)
            for k, v in m1.items():
                mlflow.log_metric(f"incr_{k}", v)
            for k in m0.keys():
                try:
                    mlflow.log_metric(f"delta_{k}", float(m1[k]) - float(m0[k]))
                except Exception:
                    pass

            arts0 = _plot_binary_eval(y_true, p0, REPORTS_DIR, prefix="big_base_compare")
            arts1 = _plot_binary_eval(y_true, p1, REPORTS_DIR, prefix="big_incr_compare")
            for k in ["roc_png", "pr_png", "cm_png"]:
                mlflow.log_artifact(arts0[k], artifact_path="eval/base")
                mlflow.log_artifact(arts1[k], artifact_path="eval/incr")

            return {
                "ds": "big",
                "run_id": run.info.run_id,
                "eval_split": "B",
                "base": m0,
                "incr": m1,
            }

    finally:
        try:
            client.close()
        finally:
            cluster.close()

def _images_split_A_B(train_manifest: str):
    import pandas as pd
    import numpy as np
    from sklearn.model_selection import train_test_split

    df = pd.read_csv(train_manifest)
    if "path" not in df.columns or "label" not in df.columns:
        raise ValueError("train_manifest musi mieć kolumny: path, label")

    strat = df["label"] if df["label"].nunique() > 1 else None
    dfA, dfB = train_test_split(
        df,
        test_size=0.5,
        random_state=42,
        shuffle=True,
        stratify=strat,
    )
    return dfA.reset_index(drop=True), dfB.reset_index(drop=True)


def _images_make_model(model_name: str, num_classes: int):
    import torch.nn as nn
    import torchvision

    if model_name == "mobilenet_v3_small":
        m = torchvision.models.mobilenet_v3_small(weights="DEFAULT")
        in_f = m.classifier[-1].in_features
        m.classifier[-1] = nn.Linear(in_f, num_classes)
        return m

    if model_name == "resnet18":
        m = torchvision.models.resnet18(weights="DEFAULT")
        in_f = m.fc.in_features
        m.fc = nn.Linear(in_f, num_classes)
        return m

    if model_name == "efficientnet_b0":
        m = torchvision.models.efficientnet_b0(weights="DEFAULT")
        in_f = m.classifier[-1].in_features
        m.classifier[-1] = nn.Linear(in_f, num_classes)
        return m

    raise ValueError(f"Nieznany model_name={model_name}")


def _images_freeze_backbone(model, model_name: str):
    for p in model.parameters():
        p.requires_grad = False

    if model_name.startswith("resnet"):
        for p in model.fc.parameters():
            p.requires_grad = True
    else:
        for p in model.classifier.parameters():
            p.requires_grad = True


def _images_unfreeze_last_params(model, n: int):
    params = list(model.parameters())
    if n <= 0:
        return
    for p in params[-n:]:
        p.requires_grad = True


def _images_eval(model, dl, device):
    import numpy as np
    import torch

    ys = []
    ps = []
    model.eval()
    with torch.no_grad():
        for x, y in dl:
            x = x.to(device)
            logits = model(x)
            pred = torch.argmax(logits, dim=1).detach().cpu().numpy()
            ys.append(y.numpy())
            ps.append(pred)
    y_true = np.concatenate(ys) if ys else np.array([], dtype=int)
    y_pred = np.concatenate(ps) if ps else np.array([], dtype=int)
    return y_true, y_pred


def _plot_cm_multiclass(y_true, y_pred, out_path: Path, title: str):
    import numpy as np
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    fig = plt.figure()
    plt.imshow(cm)
    plt.title(title)
    plt.xlabel("pred")
    plt.ylabel("true")
    for (i, j), v in np.ndenumerate(cm):
        plt.text(j, i, str(v), ha="center", va="center", fontsize=7)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def train_images_base_50_50(model_name: str, train_manifest: str, val_manifest: str) -> dict[str, Any]:
    import mlflow
    import pandas as pd
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    from PIL import Image
    from torchvision import transforms
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report

    exp_id = _mlflow_setup("retrain_images_stage2")

    dfA, dfB = _images_split_A_B(train_manifest)
    dfV = pd.read_csv(val_manifest)

    max_A = int(os.getenv("RETRAIN_IMG_MAX_A", "900"))
    max_B = int(os.getenv("RETRAIN_IMG_MAX_B", "900"))
    max_V = int(os.getenv("RETRAIN_IMG_MAX_VAL", "400"))
    dfA = dfA.head(max_A).copy()
    dfB = dfB.head(max_B).copy()
    dfV = dfV.head(max_V).copy()

    num_classes = int(pd.concat([dfA["label"], dfB["label"], dfV["label"]]).nunique())

    img_size = int(os.getenv("IMG_SIZE", "224"))
    bs = int(os.getenv("RETRAIN_IMG_BS", "8"))
    epochs_A = int(os.getenv("RETRAIN_IMG_EPOCHS_A", "2"))
    lr_A = float(os.getenv("RETRAIN_IMG_LR_A", "1e-3"))

    tfm_train = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
    ])
    tfm_eval = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])

    class ImgDS(Dataset):
        def __init__(self, df, tfm):
            self.df = df.reset_index(drop=True)
            self.tfm = tfm

        def __len__(self):
            return len(self.df)

        def __getitem__(self, idx: int):
            row = self.df.iloc[idx]
            img = Image.open(row["path"]).convert("RGB")
            x = self.tfm(img)
            y = int(row["label"])
            return x, torch.tensor(y, dtype=torch.long)

    dlA = DataLoader(ImgDS(dfA, tfm_train), batch_size=bs, shuffle=True, num_workers=0)
    dlB = DataLoader(ImgDS(dfB, tfm_eval), batch_size=bs, shuffle=False, num_workers=0)
    dlV = DataLoader(ImgDS(dfV, tfm_eval), batch_size=bs, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _images_make_model(model_name, num_classes=num_classes)
    model.to(device)

    _images_freeze_backbone(model, model_name=model_name)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr_A)
    crit = nn.CrossEntropyLoss()

    losses = []

    out_dir = MODELS_DIR / "retrain" / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / f"{model_name}_base_A.pt"

    with mlflow.start_run(run_name="images_base", experiment_id=exp_id) as run:
        mlflow.log_param("stage", "base")
        mlflow.log_param("model_name", model_name)
        mlflow.log_param("split", "A/B=50/50; train_on_A; eval_on_B+val")
        mlflow.log_param("epochs_A", epochs_A)
        mlflow.log_param("lr_A", lr_A)
        mlflow.log_param("img_size", img_size)
        mlflow.log_param("batch_size", bs)
        mlflow.log_param("num_classes", num_classes)

        model.train()
        for ep in range(epochs_A):
            total = 0.0
            steps = 0
            for x, y in dlA:
                x = x.to(device)
                y = y.to(device)
                opt.zero_grad(set_to_none=True)
                logits = model(x)
                loss = crit(logits, y)
                loss.backward()
                opt.step()
                total += float(loss.detach().cpu())
                steps += 1
            avg = total / max(1, steps)
            losses.append(avg)
            mlflow.log_metric("train_loss", avg, step=ep + 1)

        yB, pB = _images_eval(model, dlB, device)
        accB = float(accuracy_score(yB, pB)) if len(yB) else float("nan")
        f1B = float(f1_score(yB, pB, average="macro")) if len(yB) else float("nan")
        precB = float(precision_score(yB, pB, average="macro", zero_division=0)) if len(yB) else float("nan")
        recB = float(recall_score(yB, pB, average="macro", zero_division=0)) if len(yB) else float("nan")

        mlflow.log_metric("base_accuracy_B", accB)
        mlflow.log_metric("base_f1_macro_B", f1B)
        mlflow.log_metric("base_precision_macro_B", precB)
        mlflow.log_metric("base_recall_macro_B", recB)

        yV, pV = _images_eval(model, dlV, device)
        accV = float(accuracy_score(yV, pV)) if len(yV) else float("nan")
        f1V = float(f1_score(yV, pV, average="macro")) if len(yV) else float("nan")
        precV = float(precision_score(yV, pV, average="macro", zero_division=0)) if len(yV) else float("nan")
        recV = float(recall_score(yV, pV, average="macro", zero_division=0)) if len(yV) else float("nan")

        mlflow.log_metric("base_accuracy_val", accV)
        mlflow.log_metric("base_f1_macro_val", f1V)
        mlflow.log_metric("base_precision_macro_val", precV)
        mlflow.log_metric("base_recall_macro_val", recV)

        REPORTS_DIR.mkdir(parents=True, exist_ok=True)

        import matplotlib.pyplot as plt
        fig = plt.figure()
        plt.plot(list(range(1, len(losses) + 1)), losses, marker="o")
        plt.xlabel("epoch")
        plt.ylabel("train_loss")
        loss_png = REPORTS_DIR / f"images_{model_name}_base_loss.png"
        fig.savefig(loss_png, bbox_inches="tight")
        plt.close(fig)
        mlflow.log_artifact(str(loss_png), artifact_path="curves")

        cmB = Path(REPORTS_DIR) / f"images_{model_name}_base_cm_B.png"
        cmV = Path(REPORTS_DIR) / f"images_{model_name}_base_cm_val.png"
        _plot_cm_multiclass(yB, pB, cmB, title="CM (B) - base")
        _plot_cm_multiclass(yV, pV, cmV, title="CM (val) - base")
        mlflow.log_artifact(str(cmB), artifact_path="eval")
        mlflow.log_artifact(str(cmV), artifact_path="eval")

        repB = classification_report(yB, pB, output_dict=True, zero_division=0) if len(yB) else {}
        repV = classification_report(yV, pV, output_dict=True, zero_division=0) if len(yV) else {}
        Path(REPORTS_DIR).mkdir(parents=True, exist_ok=True)
        repB_path = Path(REPORTS_DIR) / f"images_{model_name}_base_report_B.json"
        repV_path = Path(REPORTS_DIR) / f"images_{model_name}_base_report_val.json"
        import json
        repB_path.write_text(json.dumps(repB, indent=2), encoding="utf-8")
        repV_path.write_text(json.dumps(repV, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(repB_path), artifact_path="eval")
        mlflow.log_artifact(str(repV_path), artifact_path="eval")

        torch.save(model.state_dict(), model_path)
        mlflow.log_artifact(str(model_path), artifact_path="model")

        return {
            "ds": "images",
            "stage": "base",
            "run_id": run.info.run_id,
            "model_name": model_name,
            "model_path": str(model_path),
            "metrics": {
                "B": {"accuracy": accB, "f1_macro": f1B, "precision_macro": precB, "recall_macro": recB},
                "val": {"accuracy": accV, "f1_macro": f1V, "precision_macro": precV, "recall_macro": recV},
            },
        }


def continue_images_training_50_50(
    model_name: str,
    train_manifest: str,
    val_manifest: str,
    base_model_path: str,
) -> dict[str, Any]:
    import mlflow
    import pandas as pd
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    from PIL import Image
    from torchvision import transforms
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report

    exp_id = _mlflow_setup("retrain_images_stage2")

    dfA, dfB = _images_split_A_B(train_manifest)
    dfV = pd.read_csv(val_manifest)

    max_B = int(os.getenv("RETRAIN_IMG_MAX_B", "900"))
    max_V = int(os.getenv("RETRAIN_IMG_MAX_VAL", "400"))
    dfB = dfB.head(max_B).copy()
    dfV = dfV.head(max_V).copy()

    num_classes = int(pd.concat([dfB["label"], dfV["label"]]).nunique())

    img_size = int(os.getenv("IMG_SIZE", "224"))
    bs = int(os.getenv("RETRAIN_IMG_BS", "8"))
    epochs_B = int(os.getenv("RETRAIN_IMG_EPOCHS_B", "2"))
    lr_B = float(os.getenv("RETRAIN_IMG_LR_B", "3e-4"))
    unfreeze_last_n = int(os.getenv("RETRAIN_IMG_UNFREEZE_LAST_N", "30"))

    tfm_train = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
    ])
    tfm_eval = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])

    class ImgDS(Dataset):
        def __init__(self, df, tfm):
            self.df = df.reset_index(drop=True)
            self.tfm = tfm

        def __len__(self):
            return len(self.df)

        def __getitem__(self, idx: int):
            row = self.df.iloc[idx]
            img = Image.open(row["path"]).convert("RGB")
            x = self.tfm(img)
            y = int(row["label"])
            return x, torch.tensor(y, dtype=torch.long)

    dlB_tr = DataLoader(ImgDS(dfB, tfm_train), batch_size=bs, shuffle=True, num_workers=0)
    dlB_ev = DataLoader(ImgDS(dfB, tfm_eval), batch_size=bs, shuffle=False, num_workers=0)
    dlV = DataLoader(ImgDS(dfV, tfm_eval), batch_size=bs, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = _images_make_model(model_name, num_classes=num_classes)
    model.load_state_dict(torch.load(base_model_path, map_location="cpu"))
    model.to(device)

    _images_freeze_backbone(model, model_name=model_name)
    _images_unfreeze_last_params(model, n=unfreeze_last_n)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr_B)
    crit = nn.CrossEntropyLoss()

    losses = []

    out_dir = MODELS_DIR / "retrain" / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / f"{model_name}_finetuned_AB.pt"

    with mlflow.start_run(run_name="images_incr", experiment_id=exp_id) as run:
        mlflow.log_param("stage", "incr")
        mlflow.log_param("model_name", model_name)
        mlflow.log_param("split", "continue_on_B(50%)->eval_on_B+val")
        mlflow.log_param("epochs_B", epochs_B)
        mlflow.log_param("lr_B", lr_B)
        mlflow.log_param("unfreeze_last_n", unfreeze_last_n)

        model.train()
        for ep in range(epochs_B):
            total = 0.0
            steps = 0
            for x, y in dlB_tr:
                x = x.to(device)
                y = y.to(device)
                opt.zero_grad(set_to_none=True)
                logits = model(x)
                loss = crit(logits, y)
                loss.backward()
                opt.step()
                total += float(loss.detach().cpu())
                steps += 1
            avg = total / max(1, steps)
            losses.append(avg)
            mlflow.log_metric("train_loss", avg, step=ep + 1)

        yB, pB = _images_eval(model, dlB_ev, device)
        accB = float(accuracy_score(yB, pB)) if len(yB) else float("nan")
        f1B = float(f1_score(yB, pB, average="macro")) if len(yB) else float("nan")
        precB = float(precision_score(yB, pB, average="macro", zero_division=0)) if len(yB) else float("nan")
        recB = float(recall_score(yB, pB, average="macro", zero_division=0)) if len(yB) else float("nan")

        mlflow.log_metric("incr_accuracy_B", accB)
        mlflow.log_metric("incr_f1_macro_B", f1B)
        mlflow.log_metric("incr_precision_macro_B", precB)
        mlflow.log_metric("incr_recall_macro_B", recB)

        yV, pV = _images_eval(model, dlV, device)
        accV = float(accuracy_score(yV, pV)) if len(yV) else float("nan")
        f1V = float(f1_score(yV, pV, average="macro")) if len(yV) else float("nan")
        precV = float(precision_score(yV, pV, average="macro", zero_division=0)) if len(yV) else float("nan")
        recV = float(recall_score(yV, pV, average="macro", zero_division=0)) if len(yV) else float("nan")

        mlflow.log_metric("incr_accuracy_val", accV)
        mlflow.log_metric("incr_f1_macro_val", f1V)
        mlflow.log_metric("incr_precision_macro_val", precV)
        mlflow.log_metric("incr_recall_macro_val", recV)

        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        import matplotlib.pyplot as plt
        fig = plt.figure()
        plt.plot(list(range(1, len(losses) + 1)), losses, marker="o")
        plt.xlabel("epoch")
        plt.ylabel("train_loss")
        loss_png = REPORTS_DIR / f"images_{model_name}_incr_loss.png"
        fig.savefig(loss_png, bbox_inches="tight")
        plt.close(fig)
        mlflow.log_artifact(str(loss_png), artifact_path="curves")

        cmB = Path(REPORTS_DIR) / f"images_{model_name}_incr_cm_B.png"
        cmV = Path(REPORTS_DIR) / f"images_{model_name}_incr_cm_val.png"
        _plot_cm_multiclass(yB, pB, cmB, title="CM (B) - incr")
        _plot_cm_multiclass(yV, pV, cmV, title="CM (val) - incr")
        mlflow.log_artifact(str(cmB), artifact_path="eval")
        mlflow.log_artifact(str(cmV), artifact_path="eval")

        repB = classification_report(yB, pB, output_dict=True, zero_division=0) if len(yB) else {}
        repV = classification_report(yV, pV, output_dict=True, zero_division=0) if len(yV) else {}
        import json
        repB_path = Path(REPORTS_DIR) / f"images_{model_name}_incr_report_B.json"
        repV_path = Path(REPORTS_DIR) / f"images_{model_name}_incr_report_val.json"
        repB_path.write_text(json.dumps(repB, indent=2), encoding="utf-8")
        repV_path.write_text(json.dumps(repV, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(repB_path), artifact_path="eval")
        mlflow.log_artifact(str(repV_path), artifact_path="eval")

        torch.save(model.state_dict(), model_path)
        mlflow.log_artifact(str(model_path), artifact_path="model")

        return {
            "ds": "images",
            "stage": "incr",
            "run_id": run.info.run_id,
            "model_name": model_name,
            "model_path": str(model_path),
            "metrics": {
                "B": {"accuracy": accB, "f1_macro": f1B, "precision_macro": precB, "recall_macro": recB},
                "val": {"accuracy": accV, "f1_macro": f1V, "precision_macro": precV, "recall_macro": recV},
            },
        }


def evaluate_images_stage2(
    model_name: str,
    train_manifest: str,
    val_manifest: str,
    base_model_path: str,
    incr_model_path: str,
) -> dict[str, Any]:
    import mlflow
    import pandas as pd
    import torch
    from torch.utils.data import Dataset, DataLoader
    from PIL import Image
    from torchvision import transforms
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

    exp_id = _mlflow_setup("retrain_images_stage2_compare")

    dfA, dfB = _images_split_A_B(train_manifest)
    dfV = pd.read_csv(val_manifest)

    max_B = int(os.getenv("RETRAIN_IMG_MAX_B", "900"))
    max_V = int(os.getenv("RETRAIN_IMG_MAX_VAL", "400"))
    dfB = dfB.head(max_B).copy()
    dfV = dfV.head(max_V).copy()

    num_classes = int(pd.concat([dfB["label"], dfV["label"]]).nunique())

    img_size = int(os.getenv("IMG_SIZE", "224"))
    bs = int(os.getenv("RETRAIN_IMG_BS", "8"))

    tfm_eval = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])

    class ImgDS(Dataset):
        def __init__(self, df, tfm):
            self.df = df.reset_index(drop=True)
            self.tfm = tfm

        def __len__(self):
            return len(self.df)

        def __getitem__(self, idx: int):
            row = self.df.iloc[idx]
            img = Image.open(row["path"]).convert("RGB")
            x = self.tfm(img)
            y = int(row["label"])
            return x, torch.tensor(y, dtype=torch.long)

    dlB = DataLoader(ImgDS(dfB, tfm_eval), batch_size=bs, shuffle=False, num_workers=0)
    dlV = DataLoader(ImgDS(dfV, tfm_eval), batch_size=bs, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    base = _images_make_model(model_name, num_classes=num_classes)
    base.load_state_dict(torch.load(base_model_path, map_location="cpu"))
    base.to(device)

    incr = _images_make_model(model_name, num_classes=num_classes)
    incr.load_state_dict(torch.load(incr_model_path, map_location="cpu"))
    incr.to(device)

    def _metrics(model, dl):
        y, p = _images_eval(model, dl, device)
        if len(y) == 0:
            return {"accuracy": float("nan"), "f1_macro": float("nan"), "precision_macro": float("nan"), "recall_macro": float("nan")}
        return {
            "accuracy": float(accuracy_score(y, p)),
            "f1_macro": float(f1_score(y, p, average="macro")),
            "precision_macro": float(precision_score(y, p, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y, p, average="macro", zero_division=0)),
        }

    m0_B = _metrics(base, dlB)
    m1_B = _metrics(incr, dlB)
    m0_V = _metrics(base, dlV)
    m1_V = _metrics(incr, dlV)

    with mlflow.start_run(run_name="images_compare", experiment_id=exp_id) as run:
        mlflow.log_param("split", "A/B=50/50; compare on B + val")
        mlflow.log_param("model_name", model_name)

        for k, v in m0_B.items():
            mlflow.log_metric(f"base_{k}_B", v)
        for k, v in m1_B.items():
            mlflow.log_metric(f"incr_{k}_B", v)
        for k, v in m0_V.items():
            mlflow.log_metric(f"base_{k}_val", v)
        for k, v in m1_V.items():
            mlflow.log_metric(f"incr_{k}_val", v)

        for k in m0_B.keys():
            try:
                mlflow.log_metric(f"delta_{k}_B", float(m1_B[k]) - float(m0_B[k]))
                mlflow.log_metric(f"delta_{k}_val", float(m1_V[k]) - float(m0_V[k]))
            except Exception:
                pass

        return {
            "ds": "images",
            "run_id": run.info.run_id,
            "eval_split": "B+val",
            "base": {"B": m0_B, "val": m0_V},
            "incr": {"B": m1_B, "val": m1_V},
            "model_name": model_name,
        }

def write_retraining_findings(tab: dict, img: dict, big: dict) -> str:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORTS_DIR / "retraining_findings.md"

    def _fmt(v):
        try:
            return f"{float(v):.6f}"
        except Exception:
            return str(v)

    lines = [
        "# Retraining (Stage2) — wnioski\n",
        "Reguła: split 50/50 (A jako baza, B jako „nowe dane”), porównanie bazowy vs dokształcony.\n",
        "## Tabular (eval na B)\n",
        f"- ROC-AUC: { _fmt(tab['base']['roc_auc']) } → { _fmt(tab['incr']['roc_auc']) }\n",
        f"- AvgPrecision: { _fmt(tab['base']['avg_precision']) } → { _fmt(tab['incr']['avg_precision']) }\n",
        f"- Accuracy: { _fmt(tab['base']['accuracy']) } → { _fmt(tab['incr']['accuracy']) }\n",
        f"- F1: { _fmt(tab['base']['f1']) } → { _fmt(tab['incr']['f1']) }\n",
        f"- LogLoss: { _fmt(tab['base']['log_loss']) } → { _fmt(tab['incr']['log_loss']) }\n",
        "\n## Images (classification; eval na B i val)\n",
        f"- B accuracy: { _fmt(img['base']['B']['accuracy']) } → { _fmt(img['incr']['B']['accuracy']) }\n",
        f"- B f1_macro: { _fmt(img['base']['B']['f1_macro']) } → { _fmt(img['incr']['B']['f1_macro']) }\n",
        f"- val accuracy: { _fmt(img['base']['val']['accuracy']) } → { _fmt(img['incr']['val']['accuracy']) }\n",
        f"- val f1_macro: { _fmt(img['base']['val']['f1_macro']) } → { _fmt(img['incr']['val']['f1_macro']) }\n",
        "\n## Big (eval na B)\n",
        f"- ROC-AUC: { _fmt(big['base']['roc_auc']) } → { _fmt(big['incr']['roc_auc']) }\n",
        f"- AvgPrecision: { _fmt(big['base']['avg_precision']) } → { _fmt(big['incr']['avg_precision']) }\n",
        f"- LogLoss: { _fmt(big['base']['log_loss']) } → { _fmt(big['incr']['log_loss']) }\n",
        "\n---\n",
        "Artefakty (ROC/PR/CM, loss curves, raporty per-klasa) są zalogowane do MLflow oraz zapisane w `/opt/airflow/reports`.\n",
    ]

    out.write_text("".join(lines), encoding="utf-8")
    return str(out)