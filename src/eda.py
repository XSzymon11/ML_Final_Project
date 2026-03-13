from __future__ import annotations

from pathlib import Path
import os

REPORTS_DIR = Path("/opt/airflow/reports")

def _ensure_reports_dir() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def _write_light_md(df, title: str, out_md: Path, max_cols: int = 40) -> str:
    import pandas as pd

    lines: list[str] = []
    lines.append(f"# {title}\n")

    lines.append("## Podstawy")
    lines.append(f"- rows: **{len(df):,}**")
    lines.append(f"- cols: **{df.shape[1]}**\n")

    lines.append("## Typy kolumn")
    dtypes = df.dtypes.astype(str)
    if len(dtypes) > max_cols:
        dtypes = dtypes.iloc[:max_cols]
        lines.append(f"_Uwaga: pokazuję tylko pierwsze {max_cols} kolumn._\n")
    lines.append("```")
    lines.append(dtypes.to_string())
    lines.append("```\n")

    lines.append("## Braki danych (top 30)")
    miss = (df.isna().mean().sort_values(ascending=False) * 100).round(2)
    miss = miss[miss > 0].head(30)
    if miss.empty:
        lines.append("- brak braków (0%)\n")
    else:
        lines.append("```")
        lines.append(miss.to_string())
        lines.append("```\n")

    num = df.select_dtypes(include=["number"])
    if not num.empty:
        lines.append("## Statystyki numeryczne (describe)")
        desc = num.describe().T
        lines.append("```")
        lines.append(desc.to_string())
        lines.append("```\n")

    cat = df.select_dtypes(include=["object", "string", "category", "bool"])
    if not cat.empty:
        lines.append("## Najczęstsze wartości (kategoryczne, top 10 per kolumna – max 10 kolumn)")
        for c in list(cat.columns)[:10]:
            vc = df[c].astype(str).value_counts(dropna=False).head(10)
            lines.append(f"### {c}")
            lines.append("```")
            lines.append(vc.to_string())
            lines.append("```\n")

    out_md.write_text("\n".join(lines), encoding="utf-8")
    return str(out_md)


def _try_full_profile_html(df, title: str, out_html: Path) -> str | None:
    try:
        from ydata_profiling import ProfileReport
    except Exception:
        return None

    kwargs = {
        "title": title,
        "minimal": True,
        "progress_bar": False,
    }

    try:
        report = ProfileReport(df, **kwargs)
    except TypeError:
        kwargs.pop("progress_bar", None)
        report = ProfileReport(df, **kwargs)

    report.to_file(out_html)
    return str(out_html)


def profile_tabular(raw_csv: str) -> dict:
    import pandas as pd

    _ensure_reports_dir()
    df = pd.read_csv(raw_csv)

    out_md = REPORTS_DIR / "eda_tabular.md"
    md_path = _write_light_md(df, "Tabular EDA (light)", out_md)

    html_path = None
    if os.getenv("EDA_FULL_PROFILE", "0") == "1":
        out_html = REPORTS_DIR / "eda_tabular.html"
        html_path = _try_full_profile_html(df, "Tabular EDA (full)", out_html)

    return {"md": md_path, "html": html_path}


def profile_big(raw_csv: str) -> dict:
    import pandas as pd

    _ensure_reports_dir()
    df = pd.read_csv(raw_csv)

    out_md = REPORTS_DIR / "eda_big.md"
    md_path = _write_light_md(df, "Big EDA (light, sample=200k)", out_md)

    html_path = None
    if os.getenv("EDA_FULL_PROFILE", "0") == "1":
        out_html = REPORTS_DIR / "eda_big.html"
        html_path = _try_full_profile_html(df, "Big EDA (full, sample=200k)", out_html)

    return {"md": md_path, "html": html_path}


def profile_images(manifest_csv: str) -> dict:
    import pandas as pd

    _ensure_reports_dir()
    df = pd.read_csv(manifest_csv)

    out_md = REPORTS_DIR / "eda_images.md"
    md_path = _write_light_md(df, "Images manifest EDA (light)", out_md)

    html_path = None
    if os.getenv("EDA_FULL_PROFILE", "0") == "1":
        out_html = REPORTS_DIR / "eda_images.html"
        html_path = _try_full_profile_html(df, "Images manifest EDA (full)", out_html)

    return {"md": md_path, "html": html_path}