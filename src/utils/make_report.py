from __future__ import annotations

from pathlib import Path
import base64
import os
import shutil
from typing import Any
from datetime import datetime, timezone

REPORTS_DIR = Path(os.getenv("REPORTS_DIR", "/opt/airflow/reports"))
MLRUNS_DIR = Path(os.getenv("MLRUNS_DIR", "/opt/airflow/mlruns"))
CFG_DIR = Path(os.getenv("CFG_DIR", "/opt/airflow/include/config"))

def _safe_mkdir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _rm_tree(p: Path) -> None:
    if not p.exists():
        return
    for child in p.rglob("*"):
        if child.is_file() or child.is_symlink():
            try:
                child.unlink()
            except Exception:
                pass
    for child in sorted([x for x in p.rglob("*") if x.is_dir()], reverse=True):
        try:
            child.rmdir()
        except Exception:
            pass
    try:
        p.rmdir()
    except Exception:
        pass


def _read_text_if_exists(p: Path) -> str:
    try:
        return p.read_text(encoding="utf-8")
    except Exception:
        return ""


def _load_yaml_if_exists(p: Path) -> dict[str, Any]:
    try:
        import yaml

        return yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}


def _fmt(x: Any, nd: int = 6) -> str:
    try:
        return f"{float(x):.{nd}f}"
    except Exception:
        return str(x)


def _get_tracking_uri() -> str:
    uri = os.getenv("MLFLOW_TRACKING_URI")
    if uri:
        return uri
    return f"file:{MLRUNS_DIR.as_posix()}"


def _mlflow_setup():
    try:
        import mlflow  # type: ignore
        from mlflow.tracking import MlflowClient  # type: ignore

        mlflow.set_tracking_uri(_get_tracking_uri())
        return mlflow, MlflowClient()
    except Exception:
        return None, None


def _find_experiment_id(client, preferred_names: list[str]) -> str | None:
    for name in preferred_names:
        exp = client.get_experiment_by_name(name)
        if exp:
            return exp.experiment_id

    try:
        exps = client.search_experiments(view_type=1)  # ACTIVE_ONLY
    except Exception:
        exps = client.list_experiments()

    tokens = [t for t in preferred_names[0].lower().split("_") if t]
    for exp in exps:
        n = (exp.name or "").lower()
        if all(t in n for t in tokens):
            return exp.experiment_id
    return None


def _search_top_runs(mlflow, exp_id: str, metric_keys: list[str], top_k: int = 3) -> tuple[str, list[dict[str, Any]]]:
    if not exp_id:
        return metric_keys[0], []

    for mk in metric_keys:
        try:
            df = mlflow.search_runs(
                experiment_ids=[exp_id],
                order_by=[f"metrics.{mk} DESC"],
                max_results=200,
            )
        except Exception:
            continue

        if df is None or len(df) == 0:
            continue

        col = f"metrics.{mk}"
        if col in df.columns:
            df = df.dropna(subset=[col])
        if len(df) == 0:
            continue

        rows: list[dict[str, Any]] = []
        for _, r in df.head(top_k).iterrows():
            rows.append(
                {
                    "run_id": r.get("run_id") or r.get("run_uuid") or "",
                    "run_name": r.get("tags.mlflow.runName", "") or "",
                    "metric": float(r.get(col)) if r.get(col) is not None else None,
                    "artifact_uri": r.get("artifact_uri", "") or "",
                }
            )
        return mk, rows

    return metric_keys[0], []


def _latest_run_with_metrics(mlflow, exp_id: str, required_metric_keys: list[str]) -> dict[str, Any] | None:
    if not exp_id:
        return None

    try:
        df = mlflow.search_runs(
            experiment_ids=[exp_id],
            order_by=["attributes.start_time DESC"],
            max_results=50,
        )
    except Exception:
        return None

    if df is None or len(df) == 0:
        return None

    for _, row in df.iterrows():
        ok = True
        out: dict[str, Any] = {
            "run_id": row.get("run_id") or "",
            "run_name": row.get("tags.mlflow.runName", "") or "",
            "artifact_uri": row.get("artifact_uri", "") or "",
        }
        for mk in required_metric_keys:
            col = f"metrics.{mk}"
            if col not in df.columns or row.get(col) is None:
                ok = False
                break
            out[mk] = row.get(col)
        if ok:
            return out

    return None


def _get_run_params(client, run_id: str) -> dict[str, str]:
    if not run_id:
        return {}
    try:
        run = client.get_run(run_id)
        return dict(getattr(run.data, "params", {}) or {})
    except Exception:
        return {}


def _copy_asset_if_exists(src: Path, dst: Path) -> bool:
    try:
        if not src.exists():
            return False
        _safe_mkdir(dst.parent)
        shutil.copy2(src, dst)
        return True
    except Exception:
        return False


def _latest_images_model_name_from_reports() -> str | None:
    pats = [
        "images_*_base_cm_B.png",
        "images_*_base_cm_val.png",
        "images_*_base_loss.png",
        "images_*_base_report_B.json",
    ]
    cands: list[Path] = []
    for pat in pats:
        cands.extend(list(REPORTS_DIR.glob(pat)))
    if not cands:
        return None
    latest = max(cands, key=lambda p: p.stat().st_mtime)
    name = latest.name
    if not name.startswith("images_"):
        return None
    try:
        mid = name[len("images_") :]
        model = mid.split("_base_")[0]
        return model or None
    except Exception:
        return None


def _bar_chart_png(title: str, labels: list[str], values: list[float], out_path: Path) -> None:
    import matplotlib.pyplot as plt

    _safe_mkdir(out_path.parent)
    plt.figure(figsize=(6.5, 3.5))
    plt.bar(labels, values)
    plt.title(title)
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def _png_to_data_uri(p: Path) -> str:
    try:
        b = p.read_bytes()
        return "data:image/png;base64," + base64.b64encode(b).decode("ascii")
    except Exception:
        return ""


def _table_md(rows: list[dict[str, Any]], metric_key: str) -> str:
    if not rows:
        return "_Brak danych w MLflow dla tej sekcji (sprawdź eksperymenty/metryki). _"
    lines = [
        f"| rank | model (run_name) | {metric_key} | run_id |",
        "|---:|---|---:|---|",
    ]
    for i, r in enumerate(rows, 1):
        rid = r.get("run_id", "")
        rn = r.get("run_name", "")
        m = r.get("metric")
        lines.append(f"| {i} | {rn} | {_fmt(m)} | {rid} |")
    return "\n".join(lines)


def build_report() -> dict[str, Path]:
    _safe_mkdir(REPORTS_DIR)
    assets_dir = REPORTS_DIR / "final_report_assets"
    _rm_tree(assets_dir)
    _safe_mkdir(assets_dir)

    tab_cfg = _load_yaml_if_exists(CFG_DIR / "tabular.yaml")
    big_cfg = _load_yaml_if_exists(CFG_DIR / "big.yaml")
    img_cfg = _load_yaml_if_exists(CFG_DIR / "images.yaml")

    def _src_str(cfg: dict[str, Any], fallback: str) -> str:
        if not cfg:
            return fallback
        if "kaggle" in cfg:
            ds = cfg["kaggle"].get("dataset", "?")
            f = cfg["kaggle"].get("file", "?")
            return f"Kaggle: `{ds}` (plik: `{f}`)"
        if cfg.get("source", {}).get("type") == "huggingface":
            repo = cfg["source"].get("hf_repo", "?")
            split = cfg["source"].get("split", "train")
            return f"Hugging Face: `{repo}` (split: `{split}`)"
        return fallback

    src_tab = _src_str(tab_cfg, "Tabular: Kaggle dataset (z konfiguracji)")
    src_big = _src_str(big_cfg, "Big: Kaggle PaySim / duży CSV (z konfiguracji)")
    src_img = _src_str(img_cfg, "Images: Hugging Face (z konfiguracji)")

    mlflow, client = _mlflow_setup()
    mlflow_ok = mlflow is not None and client is not None

    automl_candidates = {
        "tabular": ["automl_tabular"],
        "big": ["automl_big"],
        "images": ["automl_images_classification", "automl_images", "automl_images_detection"],
    }

    automl_metrics = {
        "tabular": ["roc_auc", "f1", "accuracy"],
        "big": ["roc_auc", "f1", "accuracy"],
        "images": ["accuracy", "f1_macro", "f1"],
    }

    top3: dict[str, dict[str, Any]] = {}
    if mlflow_ok:
        for ds, names in automl_candidates.items():
            exp_id = _find_experiment_id(client, names)
            metric_used, rows = _search_top_runs(mlflow, exp_id or "", automl_metrics[ds], 3)
            top3[ds] = {"exp_id": exp_id, "metric": metric_used, "rows": rows}

            if rows:
                labels = [r.get("run_name") or (r.get("run_id") or "")[:8] for r in rows]
                values = [float(r.get("metric") or 0.0) for r in rows]
                _bar_chart_png(
                    title=f"{ds}: TOP-3 ({metric_used})",
                    labels=labels,
                    values=values,
                    out_path=assets_dir / f"top3_{ds}.png",
                )
    else:
        for ds in automl_candidates.keys():
            top3[ds] = {"exp_id": None, "metric": automl_metrics[ds][0], "rows": []}

    retrain_candidates = {
        "tabular": ["retrain_tabular_stage2_compare", "retrain_tabular_stage2", "retrain_tabular"],
        "big": ["retrain_big_stage2_compare", "retrain_big_stage2", "retrain_big"],
        "images": ["retrain_images_stage2_compare", "retrain_images_stage2", "retrain_images"],
    }

    primary_metric = {
        "tabular": "roc_auc",
        "big": "roc_auc",
        "images": "accuracy",
    }

    def _compare_pairs(ds: str, m: str) -> list[list[str]]:
        """Try a few common naming schemes used across the project."""
        if ds == "images":
            return [
                [f"base_{m}_val", f"incr_{m}_val"],
                [f"base_{m}_B", f"incr_{m}_B"],
                [f"base_{m}", f"incr_{m}"],
                [f"base_{m}", f"finetuned_{m}"],
                [f"A_{m}", f"B_{m}"],
            ]
        return [
            [f"base_{m}", f"incr_{m}"],
            [f"base_{m}", f"finetuned_{m}"],
            [f"A_{m}", f"B_{m}"],
        ]

    compare: dict[str, dict[str, Any] | None] = {"tabular": None, "big": None, "images": None}
    if mlflow_ok:
        for ds, names in retrain_candidates.items():
            exp_id = _find_experiment_id(client, names)
            found = None
            for pair in _compare_pairs(ds, primary_metric[ds]):
                found = _latest_run_with_metrics(mlflow, exp_id or "", pair)
                if found:
                    found["keys"] = pair
                    split = ""
                    if pair[0].endswith("_val") or pair[1].endswith("_val"):
                        split = "val"
                    elif pair[0].endswith("_B") or pair[1].endswith("_B"):
                        split = "B"
                    found["split"] = split
                    break
            compare[ds] = found

            if found:
                k1, k2 = found["keys"]
                b = float(found.get(k1))
                i = float(found.get(k2))
                split = found.get("split") or ""
                suffix = f"_{split}" if split else ""
                _bar_chart_png(
                    title=f"{ds}: base vs incr ({primary_metric[ds]}){(' - ' + split) if split else ''}",
                    labels=["base", "incr"],
                    values=[b, i],
                    out_path=assets_dir / f"retrain_{ds}{suffix}.png",
                )

        try:
            if compare.get("images") and compare["images"].get("run_id"):
                rid = compare["images"].get("run_id", "")
                run = client.get_run(rid)
                m = dict(getattr(run.data, "metrics", {}) or {})
                b = m.get("base_accuracy_B")
                i = m.get("incr_accuracy_B")
                if b is not None and i is not None:
                    _bar_chart_png(
                        title="images: base vs incr (accuracy - B)",
                        labels=["base", "incr"],
                        values=[float(b), float(i)],
                        out_path=assets_dir / "retrain_images_B.png",
                    )
        except Exception:
            pass

    def _delta_line(ds: str) -> str:
        r = compare.get(ds)
        m = primary_metric[ds]
        if not r:
            return f"- **{ds}**: brak porównania w MLflow (nie znaleziono pary metryk base_* i incr_*)."
        k1, k2 = r["keys"]
        b = float(r.get(k1))
        i = float(r.get(k2))
        d = i - b
        sign = "+" if d >= 0 else ""
        split = r.get("split")
        split_txt = f" ({split})" if split else ""
        return f"- **{ds}**{split_txt}: base={_fmt(b)} → incr={_fmt(i)} (**{sign}{_fmt(d)}**)"

    img_model_name: str | None = None
    if compare.get("images") and compare["images"].get("run_id"):
        params = _get_run_params(client, compare["images"].get("run_id", ""))
        img_model_name = params.get("model_name") or None
    img_model_name = img_model_name or _latest_images_model_name_from_reports() or os.getenv("IMAGES_MODEL_NAME")

    copied_imgs: list[str] = []
    if img_model_name:
        img_assets = {
            "images_base_loss.png": REPORTS_DIR / f"images_{img_model_name}_base_loss.png",
            "images_incr_loss.png": REPORTS_DIR / f"images_{img_model_name}_incr_loss.png",
            "images_base_cm_B.png": REPORTS_DIR / f"images_{img_model_name}_base_cm_B.png",
            "images_incr_cm_B.png": REPORTS_DIR / f"images_{img_model_name}_incr_cm_B.png",
            "images_base_cm_val.png": REPORTS_DIR / f"images_{img_model_name}_base_cm_val.png",
            "images_incr_cm_val.png": REPORTS_DIR / f"images_{img_model_name}_incr_cm_val.png",
        }
        for out_name, src in img_assets.items():
            if _copy_asset_if_exists(src, assets_dir / out_name):
                copied_imgs.append(out_name)

    extra_eval_assets = {
        "tabular_base_compare_roc.png": REPORTS_DIR / "tabular_base_compare_roc.png",
        "tabular_base_compare_pr.png": REPORTS_DIR / "tabular_base_compare_pr.png",
        "tabular_base_compare_cm.png": REPORTS_DIR / "tabular_base_compare_cm.png",
        "tabular_incr_compare_roc.png": REPORTS_DIR / "tabular_incr_compare_roc.png",
        "tabular_incr_compare_pr.png": REPORTS_DIR / "tabular_incr_compare_pr.png",
        "tabular_incr_compare_cm.png": REPORTS_DIR / "tabular_incr_compare_cm.png",
        "big_base_compare_roc.png": REPORTS_DIR / "big_base_compare_roc.png",
        "big_base_compare_pr.png": REPORTS_DIR / "big_base_compare_pr.png",
        "big_base_compare_cm.png": REPORTS_DIR / "big_base_compare_cm.png",
        "big_incr_compare_roc.png": REPORTS_DIR / "big_incr_compare_roc.png",
        "big_incr_compare_pr.png": REPORTS_DIR / "big_incr_compare_pr.png",
        "big_incr_compare_cm.png": REPORTS_DIR / "big_incr_compare_cm.png",
    }
    for out_name, src in extra_eval_assets.items():
        _copy_asset_if_exists(src, assets_dir / out_name)

    models_results_md = _read_text_if_exists(REPORTS_DIR / "models_results.md")
    retraining_findings_md = _read_text_if_exists(REPORTS_DIR / "retraining_findings.md")

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    def _img_md(name: str, caption: str | None = None) -> str:
        """Include image in markdown only if it exists in assets_dir."""
        if not (assets_dir / name).exists():
            return ""
        cap = f"**{caption}**\n\n" if caption else ""
        return cap + f"![](final_report_assets/{name})\n\n"

    tabular_viz = (
        _img_md("retrain_tabular.png", "Tabular: base vs incr (ROC-AUC)")
        + _img_md("tabular_base_compare_roc.png", "Tabular: ROC (base)")
        + _img_md("tabular_incr_compare_roc.png", "Tabular: ROC (incr)")
        + _img_md("tabular_base_compare_pr.png", "Tabular: PR (base)")
        + _img_md("tabular_incr_compare_pr.png", "Tabular: PR (incr)")
        + _img_md("tabular_base_compare_cm.png", "Tabular: CM (base)")
        + _img_md("tabular_incr_compare_cm.png", "Tabular: CM (incr)")
    )

    big_viz = (
        _img_md("retrain_big.png", "Big: base vs incr (ROC-AUC)")
        + _img_md("big_base_compare_roc.png", "Big: ROC (base)")
        + _img_md("big_incr_compare_roc.png", "Big: ROC (incr)")
        + _img_md("big_base_compare_pr.png", "Big: PR (base)")
        + _img_md("big_incr_compare_pr.png", "Big: PR (incr)")
        + _img_md("big_base_compare_cm.png", "Big: CM (base)")
        + _img_md("big_incr_compare_cm.png", "Big: CM (incr)")
    )

    images_viz = (
        _img_md("retrain_images_val.png", "Images: base vs incr (accuracy, val)")
        + _img_md("retrain_images_B.png", "Images: base vs incr (accuracy, B)")
        + _img_md("images_base_loss.png", "Images: loss curve (base)")
        + _img_md("images_incr_loss.png", "Images: loss curve (incr)")
        + _img_md("images_base_cm_B.png", "Images: CM (B) - base")
        + _img_md("images_incr_cm_B.png", "Images: CM (B) - incr")
        + _img_md("images_base_cm_val.png", "Images: CM (val) - base")
        + _img_md("images_incr_cm_val.png", "Images: CM (val) - incr")
    )

    md = f"""# Raport końcowy (Zajęcia 4)

> Wygenerowano automatycznie: **{now_utc}**

## 1) Problem i motyw danych
Pipeline produkcyjny ML (Airflow + MLflow): ingest → DQ/EDA/prep → AutoML TOP‑3 → retrain (50/50) → raport.

## 2) Skąd dane i jak spełniają wymogi 3 zbiorów?

Dziedziną którą wybrałem są finanse, moje zbiory spełniają założenia zadania, tj

- **Tabular**: {src_tab}
- **Big**: {src_big}
- **Images**: {src_img}

Dane tabular i big są z kaggle'a a obrazy z huggingface'a. Dostęp do danych mamy poprzez API i wygenerowane klucze - dane są pobierane przy wywoływaniu DAG#1 ingest_eda_prep.py

## 3) Najlepsze 3 modele per zbiór (AutoML)
### Tabular ({top3['tabular']['metric']})
{_table_md(top3['tabular']['rows'], top3['tabular']['metric'])}

{_img_md('top3_tabular.png') or '_Brak wykresu TOP‑3 (tabular)_' }

### Images ({top3['images']['metric']})
{_table_md(top3['images']['rows'], top3['images']['metric'])}

{_img_md('top3_images.png') or '_Brak wykresu TOP‑3 (images)_' }

### Big ({top3['big']['metric']})
{_table_md(top3['big']['rows'], top3['big']['metric'])}

{_img_md('top3_big.png') or '_Brak wykresu TOP‑3 (big)_' }

## 4) Efekt dokształcania (50/50): base vs incr (dokształcony)
{_delta_line('tabular')}
{_delta_line('images')}
{_delta_line('big')}

### Tabular — metryki i wykresy
{tabular_viz if tabular_viz else '_Brak wykresów porównawczych (sprawdź /reports i MLflow)_' }

### Images — porównanie po retrainie{f" (model: {img_model_name})" if img_model_name else ""}
{images_viz if images_viz else '_Brak wykresów porównawczych dla images (sprawdź czy powstały pliki images_*_base_* i images_*_incr_* w /reports)_' }

### Big — metryki i wykresy
{big_viz if big_viz else '_Brak wykresów porównawczych (sprawdź /reports i MLflow)_' }

## 5) Co dalej (hipotezy)
1) Dodać **k‑fold** lub osobny test set + tuning progu pod F1/PR‑AUC.
2) Dla TOP‑1 rodziny uruchomić **tuning** hiperparametrów (2–3 warianty).

---

## Załączniki
### AutoML tabelki: `reports/models_results.md`
{models_results_md if models_results_md else '_Brak pliku models_results.md w /reports_'}

### Retraining findings: `reports/retraining_findings.md`
{retraining_findings_md if retraining_findings_md else '_Brak pliku retraining_findings.md w /reports_'}
"""

    md_path = REPORTS_DIR / "final_report.md"
    md_path.write_text(md, encoding="utf-8")
    md_path_alt = REPORTS_DIR / "final_raport.md"
    try:
        md_path_alt.write_text(md, encoding="utf-8")
    except Exception:
        pass

    def _img_html(name: str) -> str:
        p = assets_dir / name
        if not p.exists():
            return "<p><em>Brak wykresu</em></p>"
        uri = _png_to_data_uri(p)
        if not uri:
            return "<p><em>Brak wykresu</em></p>"
        return f'<img src="{uri}" alt="{name}" style="max-width: 920px; width: 100%; height: auto; border: 1px solid #eee; border-radius: 10px;" />'

    def _escape(s: str) -> str:
        return (
            s.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
        )

    html_body = ""
    try:
        import markdown as mdlib  # type: ignore

        html_body = mdlib.markdown(md, extensions=["tables", "fenced_code"])
    except Exception:
        html_body = "<pre>" + _escape(md) + "</pre>"

    replacements: dict[str, str] = {}
    for p in assets_dir.glob("*.png"):
        replacements[f"final_report_assets/{p.name}"] = _img_html(p.name)

    for src, img_tag in replacements.items():
        html_body = html_body.replace(f'src="{src}"', f'src="{src}" data-embedded="1"')

    import re

    def repl(match: re.Match[str]) -> str:
        src = match.group(1)
        if src in replacements:
            return replacements[src]
        return match.group(0)

    html_body = re.sub(r'<img[^>]*src="([^"]+)"[^>]*>', repl, html_body)

    html = f"""<!doctype html>
<html lang=\"pl\">
<head>
  <meta charset=\"utf-8\"/>
  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\"/>
  <title>Raport końcowy</title>
  <style>
    body {{ font-family: system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif; margin: 24px; color: #111; }}
    h1,h2,h3 {{ margin-top: 1.2em; }}
    code, pre {{ background: #f6f8fa; }}
    pre {{ padding: 12px; overflow-x: auto; border-radius: 10px; }}
    table {{ border-collapse: collapse; width: 100%; margin: 12px 0; }}
    th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
    th {{ background: #f2f2f2; }}
    blockquote {{ border-left: 4px solid #ddd; padding-left: 12px; color: #444; }}
  </style>
</head>
<body>
{html_body}
</body>
</html>
"""

    html_path = REPORTS_DIR / "final_report.html"
    html_path.write_text(html, encoding="utf-8")
    html_path_alt = REPORTS_DIR / "final_raport.html"
    try:
        html_path_alt.write_text(html, encoding="utf-8")
    except Exception:
        pass

    return {
        "md": md_path,
        "html": html_path,
        "md_alt": md_path_alt,
        "html_alt": html_path_alt,
        "assets_dir": assets_dir,
    }


if __name__ == "__main__":
    out = build_report()
    print("OK:", {k: str(v) for k, v in out.items()})