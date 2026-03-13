from __future__ import annotations

from airflow.decorators import dag, task
from pendulum import datetime

from src.io import ingest_tabular, ingest_big, ingest_images
from src.dq import run_ge_suite_tabular, run_ge_suite_big, run_dq_images
from src.eda import profile_tabular, profile_big, profile_images
from src.prep import prep_tabular, prep_big, prep_images


@dag(
    schedule=None,
    start_date=datetime(2025, 11, 1),
    catchup=False,
    tags=["ingest", "eda", "prep"],
)
def ingest_eda_prep():

    @task
    def t_ingest_tabular():
        return ingest_tabular()

    @task
    def t_dq_tabular(meta: dict):
        return run_ge_suite_tabular(meta["raw_csv"])

    @task
    def t_eda_tabular(meta: dict):
        return profile_tabular(meta["raw_csv"])

    @task
    def t_prep_tabular(meta: dict):
        return prep_tabular(meta["raw_csv"])

    @task
    def t_ingest_big():
        return ingest_big()

    @task
    def t_dq_big(meta: dict):
        return run_ge_suite_big(meta["raw_csv"])

    @task
    def t_eda_big(meta: dict):
        return profile_big(meta["raw_csv"])

    @task
    def t_prep_big(meta: dict):
        return prep_big(meta["raw_csv"])

    @task
    def t_ingest_images():
        return ingest_images()

    @task
    def t_dq_images(meta: dict):
        return run_dq_images(meta["manifest_csv"])

    @task
    def t_eda_images(meta: dict):
        return profile_images(meta["manifest_csv"])

    @task
    def t_prep_images(meta: dict):
        return prep_images(meta["manifest_csv"])

    tab_meta = t_ingest_tabular()
    tab_dq = t_dq_tabular(tab_meta)
    tab_eda = t_eda_tabular(tab_meta)
    tab_prep = t_prep_tabular(tab_meta)
    tab_dq >> tab_eda >> tab_prep

    big_meta = t_ingest_big()
    big_dq = t_dq_big(big_meta)
    big_eda = t_eda_big(big_meta)
    big_prep = t_prep_big(big_meta)
    big_dq >> big_eda >> big_prep

    img_meta = t_ingest_images()
    img_dq = t_dq_images(img_meta)
    img_eda = t_eda_images(img_meta)
    img_prep = t_prep_images(img_meta)
    img_dq >> img_eda >> img_prep


ingest_eda_prep()