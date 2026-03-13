# Images manifest EDA (light)

## Podstawy
- rows: **1,100**
- cols: **4**

## Typy kolumn
```
path          object
label          int64
label_name    object
split         object
```

## Braki danych (top 30)
- brak braków (0%)

## Statystyki numeryczne (describe)
```
        count  mean       std  min  25%  50%  75%   max
label  1100.0   5.0  3.163716  0.0  2.0  5.0  8.0  10.0
```

## Najczęstsze wartości (kategoryczne, top 10 per kolumna – max 10 kolumn)
### path
```
path
/opt/airflow/data/images/raw/train/train_000000.png    1
/opt/airflow/data/images/raw/train/train_000731.png    1
/opt/airflow/data/images/raw/train/train_000737.png    1
/opt/airflow/data/images/raw/train/train_000736.png    1
/opt/airflow/data/images/raw/train/train_000735.png    1
/opt/airflow/data/images/raw/train/train_000734.png    1
/opt/airflow/data/images/raw/train/train_000733.png    1
/opt/airflow/data/images/raw/train/train_000732.png    1
/opt/airflow/data/images/raw/train/train_000730.png    1
/opt/airflow/data/images/raw/train/train_000756.png    1
```

### label_name
```
label_name
AK-47       100
AWP         100
Famas       100
Galil-AR    100
Glock       100
M4A1        100
M4A4        100
P-90        100
SG-553      100
UMP         100
```

### split
```
split
train    1100
```
