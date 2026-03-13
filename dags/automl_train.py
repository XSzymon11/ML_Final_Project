from __future__ import annotations

from pendulum import datetime

try:
    from airflow.decorators import dag, task
except Exception:
    from airflow.sdk import dag, task  # type: ignore

from src.automl import (
    ensure_automl_inputs,
    train_tabular_model,
    train_big_model,
    train_image_classifier,
    select_top3_and_write_md,
)


@dag(
    schedule=None,
    start_date=datetime(2025, 11, 1),
    catchup=False,
    tags=["automl"],
)
def automl_train():

    @task
    def t_check_inputs() -> dict:
        return ensure_automl_inputs()

    inputs = t_check_inputs()

    @task
    def t_train_tabular(inputs: dict, model_name: str) -> dict:
        return train_tabular_model(model_name=model_name, clean_path=inputs["tabular"])

    @task
    def t_train_big(inputs: dict, model_name: str) -> dict:
        return train_big_model(model_name=model_name, big_path=inputs["big"])

    @task
    def t_train_images(inputs: dict, model_name: str) -> dict:
        return train_image_classifier(
            model_name=model_name,
            train_manifest=inputs["images_train"],
            val_manifest=inputs["images_val"],
        )

    @task
    def t_select_top3(dataset: str, runs: list[dict], metric_key: str) -> dict:
        return select_top3_and_write_md(dataset=dataset, runs=runs, metric_key=metric_key)

    tab_models = ["logreg", "rf", "xgb", "mlp"]
    big_models = ["xgb_dask_small", "xgb_dask_medium", "xgb_dask_dart"]
    img_models = ["resnet18", "mobilenet_v3_small", "efficientnet_b0"]

    tab_runs = t_train_tabular.partial(inputs=inputs).expand(model_name=tab_models)

    big_runs = (
        t_train_big.override(max_active_tis_per_dag=1)
        .partial(inputs=inputs)
        .expand(model_name=big_models)
    )

    img_runs = (
        t_train_images.override(max_active_tis_per_dag=1)
        .partial(inputs=inputs)
        .expand(model_name=img_models)
    )

    tab_top3 = t_select_top3(dataset="tabular", runs=tab_runs, metric_key="roc_auc")
    img_top3 = t_select_top3(dataset="images", runs=img_runs, metric_key="accuracy")
    big_top3 = t_select_top3(dataset="big", runs=big_runs, metric_key="roc_auc")

    @task
    def t_merge_results(tab: dict, img: dict, big: dict) -> str:
        from pathlib import Path

        out = Path("/opt/airflow/reports") / "models_results.md"
        out.parent.mkdir(parents=True, exist_ok=True)

        lines = [
            "# AutoML — TOP-3 per zbiór\n",
            "## Tabular\n",
            tab.get("md", ""),
            "\n## Images (Classification)\n",
            img.get("md", ""),
            "\n## Big\n",
            big.get("md", ""),
            "",
        ]
        out.write_text("\n".join(lines), encoding="utf-8")
        return str(out)

    t_merge_results(tab_top3, img_top3, big_top3)


automl_train()