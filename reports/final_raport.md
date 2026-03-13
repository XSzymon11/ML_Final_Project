# Raport końcowy (Zajęcia 4)

> Wygenerowano automatycznie: **2026-01-02 22:02 UTC**

## 1) Problem i motyw danych
Pipeline produkcyjny ML (Airflow + MLflow): ingest → DQ/EDA/prep → AutoML TOP‑3 → retrain (50/50) → raport.

## 2) Skąd dane i jak spełniają wymogi 3 zbiorów?

Dziedziną którą wybrałem są finanse, moje zbiory spełniają założenia zadania, tj

- **Tabular**: Kaggle: `altruistdelhite04/loan-prediction-problem-dataset` (plik: `train_u6lujuX_CVtuZ9i.csv`)
- **Big**: Kaggle: `ealaxi/paysim1` (plik: `PS_20174392719_1491204439457_log.csv`)
- **Images**: Hugging Face: `Kaludi/data-csgo-weapon-classification` (split: `train`)

Dane tabular i big są z kaggle'a a obrazy z huggingface'a. Dostęp do danych mamy poprzez API i wygenerowane klucze - dane są pobierane przy wywoływaniu DAG#1 ingest_eda_prep.py

## 3) Najlepsze 3 modele per zbiór (AutoML)
### Tabular (roc_auc)
| rank | model (run_name) | roc_auc | run_id |
|---:|---|---:|---|
| 1 | mlp | 0.862539 | 572ec521035b4cfda27e767c97d3eb69 |
| 2 | logreg | 0.851393 | 13477fcae732470dbc979af0bd973ba1 |
| 3 | rf | 0.792105 | 73f78154a71943b9b61fb55c76f12452 |

![](final_report_assets/top3_tabular.png)



### Images (accuracy)
| rank | model (run_name) | accuracy | run_id |
|---:|---|---:|---|
| 1 | mobilenet_v3_small | 0.466667 | 35e83a0394a84eec8d2870113be3e9c8 |
| 2 | resnet18 | 0.466667 | 462799be583e4ef18ba59195369c14f4 |
| 3 | efficientnet_b0 | 0.400000 | 39588288c4d2423eac7e253ccae44160 |

![](final_report_assets/top3_images.png)



### Big (roc_auc)
| rank | model (run_name) | roc_auc | run_id |
|---:|---|---:|---|
| 1 | xgb_dask_medium | 0.993585 | c5ef22dabd674efaa9f5fe10ba3f3ae4 |
| 2 | xgb_dask_dart | 0.986575 | 03d52e663ca84ecca536de93c3238123 |
| 3 | xgb_dask_small | 0.984732 | 16e9afb6a937425d9ba05dc46ccd64fd |

![](final_report_assets/top3_big.png)



## 4) Efekt dokształcania (50/50): base vs incr (dokształcony)
- **tabular**: base=0.765156 → incr=0.820177 (**+0.055021**)
- **images** (val): base=0.481818 → incr=0.700000 (**+0.218182**)
- **big**: base=0.973856 → incr=0.999123 (**+0.025267**)

### Tabular — metryki i wykresy
**Tabular: base vs incr (ROC-AUC)**

![](final_report_assets/retrain_tabular.png)

**Tabular: ROC (base)**

![](final_report_assets/tabular_base_compare_roc.png)

**Tabular: ROC (incr)**

![](final_report_assets/tabular_incr_compare_roc.png)

**Tabular: PR (base)**

![](final_report_assets/tabular_base_compare_pr.png)

**Tabular: PR (incr)**

![](final_report_assets/tabular_incr_compare_pr.png)

**Tabular: CM (base)**

![](final_report_assets/tabular_base_compare_cm.png)

**Tabular: CM (incr)**

![](final_report_assets/tabular_incr_compare_cm.png)



### Images — porównanie po retrainie (model: mobilenet_v3_small)
**Images: base vs incr (accuracy, val)**

![](final_report_assets/retrain_images_val.png)

**Images: base vs incr (accuracy, B)**

![](final_report_assets/retrain_images_B.png)

**Images: loss curve (base)**

![](final_report_assets/images_base_loss.png)

**Images: loss curve (incr)**

![](final_report_assets/images_incr_loss.png)

**Images: CM (B) - base**

![](final_report_assets/images_base_cm_B.png)

**Images: CM (B) - incr**

![](final_report_assets/images_incr_cm_B.png)

**Images: CM (val) - base**

![](final_report_assets/images_base_cm_val.png)

**Images: CM (val) - incr**

![](final_report_assets/images_incr_cm_val.png)



### Big — metryki i wykresy
**Big: base vs incr (ROC-AUC)**

![](final_report_assets/retrain_big.png)

**Big: ROC (base)**

![](final_report_assets/big_base_compare_roc.png)

**Big: ROC (incr)**

![](final_report_assets/big_incr_compare_roc.png)

**Big: PR (base)**

![](final_report_assets/big_base_compare_pr.png)

**Big: PR (incr)**

![](final_report_assets/big_incr_compare_pr.png)

**Big: CM (base)**

![](final_report_assets/big_base_compare_cm.png)

**Big: CM (incr)**

![](final_report_assets/big_incr_compare_cm.png)



## 5) Co dalej (hipotezy)
1) Dodać **k‑fold** lub osobny test set + tuning progu pod F1/PR‑AUC.
2) Dla TOP‑1 rodziny uruchomić **tuning** hiperparametrów (2–3 warianty).

---

## Załączniki
### AutoML tabelki: `reports/models_results.md`
# AutoML — TOP-3 per zbiór

## Tabular

### tabular — TOP-3 po **roc_auc**

| rank | model | metric | run_id | artifact |
|---:|---|---:|---|---|
| 1 | mlp | 0.862539 | 572ec521035b4cfda27e767c97d3eb69 | /opt/airflow/models/tabular/mlp.pkl |
| 2 | logreg | 0.851393 | 13477fcae732470dbc979af0bd973ba1 | /opt/airflow/models/tabular/logreg.pkl |
| 3 | rf | 0.792105 | 73f78154a71943b9b61fb55c76f12452 | /opt/airflow/models/tabular/rf.pkl |

## Images (Classification)

### images — TOP-3 po **accuracy**

| rank | model | metric | run_id | artifact |
|---:|---|---:|---|---|
| 1 | resnet18 | 0.466667 | 462799be583e4ef18ba59195369c14f4 | /opt/airflow/models/images/resnet18.pt |
| 2 | mobilenet_v3_small | 0.466667 | 35e83a0394a84eec8d2870113be3e9c8 | /opt/airflow/models/images/mobilenet_v3_small.pt |
| 3 | efficientnet_b0 | 0.400000 | 39588288c4d2423eac7e253ccae44160 | /opt/airflow/models/images/efficientnet_b0.pt |

## Big

### big — TOP-3 po **roc_auc**

| rank | model | metric | run_id | artifact |
|---:|---|---:|---|---|
| 1 | xgb_dask_medium | 0.993585 | c5ef22dabd674efaa9f5fe10ba3f3ae4 | /opt/airflow/models/big/xgb_dask_medium.json |
| 2 | xgb_dask_dart | 0.986575 | 03d52e663ca84ecca536de93c3238123 | /opt/airflow/models/big/xgb_dask_dart.json |
| 3 | xgb_dask_small | 0.984732 | 16e9afb6a937425d9ba05dc46ccd64fd | /opt/airflow/models/big/xgb_dask_small.json |


### Retraining findings: `reports/retraining_findings.md`
# Retraining (Stage2) — wnioski
Reguła: split 50/50 (A jako baza, B jako „nowe dane”), porównanie bazowy vs dokształcony.
## Tabular (eval na B)
- ROC-AUC: 0.765156 → 0.820177
- AvgPrecision: 0.828337 → 0.899605
- Accuracy: 0.775244 → 0.794788
- F1: 0.840647 → 0.848921
- LogLoss: 3.880296 → 4.044626

## Images (classification; eval na B i val)
- B accuracy: 0.543561 → 0.890152
- B f1_macro: 0.539323 → 0.890260
- val accuracy: 0.481818 → 0.700000
- val f1_macro: 0.472697 → 0.696904

## Big (eval na B)
- ROC-AUC: 0.973856 → 0.999123
- AvgPrecision: 0.654910 → 0.877663
- LogLoss: 0.008249 → 0.002128

---
Artefakty (ROC/PR/CM, loss curves, raporty per-klasa) są zalogowane do MLflow oraz zapisane w `/opt/airflow/reports`.

