from __future__ import annotations

from airflow.decorators import dag, task
from pendulum import datetime

from src.automl import ensure_automl_inputs
from src.retrain import (
    train_tabular_base_50_50,
    continue_tabular_training_50_50,
    evaluate_tabular_stage2,
    train_big_base_50_50,
    continue_big_training_50_50,
    evaluate_big_stage2,
    train_images_base_50_50,
    continue_images_training_50_50,
    evaluate_images_stage2,
    write_retraining_findings,
)


@dag(
    schedule=None,
    start_date=datetime(2025, 11, 1),
    catchup=False,
    tags=["retrain"],
)
def retrain_stage2():

    @task
    def t_inputs() -> dict:
        return ensure_automl_inputs()

    inputs = t_inputs()

    @task
    def t_tabular_base(inputs: dict) -> dict:
        return train_tabular_base_50_50(clean_path=inputs["tabular"])

    @task
    def t_tabular_incr(inputs: dict, base: dict) -> dict:
        return continue_tabular_training_50_50(
            clean_path=inputs["tabular"],
            base_model_path=base["model_path"],
        )

    @task
    def t_tabular_eval(inputs: dict, base: dict, incr: dict) -> dict:
        return evaluate_tabular_stage2(
            clean_path=inputs["tabular"],
            base_model_path=base["model_path"],
            incr_model_path=incr["model_path"],
        )

    tab_base = t_tabular_base(inputs)
    tab_incr = t_tabular_incr(inputs, tab_base)
    tab_eval = t_tabular_eval(inputs, tab_base, tab_incr)
    tab_base >> tab_incr >> tab_eval

    @task
    def t_images_base(inputs: dict) -> dict:
        return train_images_base_50_50(
            model_name="mobilenet_v3_small",
            train_manifest=inputs["images_train"],
            val_manifest=inputs["images_val"],
        )

    @task
    def t_images_incr(inputs: dict, base: dict) -> dict:
        return continue_images_training_50_50(
            model_name=base["model_name"],
            train_manifest=inputs["images_train"],
            val_manifest=inputs["images_val"],
            base_model_path=base["model_path"],
        )

    @task
    def t_images_eval(inputs: dict, base: dict, incr: dict) -> dict:
        return evaluate_images_stage2(
            model_name=base["model_name"],
            train_manifest=inputs["images_train"],
            val_manifest=inputs["images_val"],
            base_model_path=base["model_path"],
            incr_model_path=incr["model_path"],
        )

    img_base = t_images_base(inputs)
    img_incr = t_images_incr(inputs, img_base)
    img_eval = t_images_eval(inputs, img_base, img_incr)
    img_base >> img_incr >> img_eval

    @task
    def t_big_base(inputs: dict) -> dict:
        return train_big_base_50_50(big_path=inputs["big"])

    @task
    def t_big_incr(inputs: dict, base: dict) -> dict:
        return continue_big_training_50_50(
            big_path=inputs["big"],
            base_model_path=base["model_path"],
        )

    @task
    def t_big_eval(inputs: dict, base: dict, incr: dict) -> dict:
        return evaluate_big_stage2(
            big_path=inputs["big"],
            base_model_path=base["model_path"],
            incr_model_path=incr["model_path"],
        )

    big_base = t_big_base.override(max_active_tis_per_dag=1)(inputs)
    big_incr = t_big_incr.override(max_active_tis_per_dag=1)(inputs, big_base)
    big_eval = t_big_eval.override(max_active_tis_per_dag=1)(inputs, big_base, big_incr)
    big_base >> big_incr >> big_eval

    @task
    def t_write_findings(tab: dict, img: dict, big: dict) -> str:
        return write_retraining_findings(tab=tab, img=img, big=big)

    t_write_findings(tab_eval, img_eval, big_eval)


retrain_stage2()