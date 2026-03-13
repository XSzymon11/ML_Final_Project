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
