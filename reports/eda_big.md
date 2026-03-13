# Big EDA (light, sample=200k)

## Podstawy
- rows: **6,362,620**
- cols: **11**

## Typy kolumn
```
step                int64
type               object
amount            float64
nameOrig           object
oldbalanceOrg     float64
newbalanceOrig    float64
nameDest           object
oldbalanceDest    float64
newbalanceDest    float64
isFraud             int64
isFlaggedFraud      int64
```

## Braki danych (top 30)
- brak braków (0%)

## Statystyki numeryczne (describe)
```
                    count          mean           std  min       25%         50%           75%           max
step            6362620.0  2.433972e+02  1.423320e+02  1.0    156.00     239.000  3.350000e+02  7.430000e+02
amount          6362620.0  1.798619e+05  6.038582e+05  0.0  13389.57   74871.940  2.087215e+05  9.244552e+07
oldbalanceOrg   6362620.0  8.338831e+05  2.888243e+06  0.0      0.00   14208.000  1.073152e+05  5.958504e+07
newbalanceOrig  6362620.0  8.551137e+05  2.924049e+06  0.0      0.00       0.000  1.442584e+05  4.958504e+07
oldbalanceDest  6362620.0  1.100702e+06  3.399180e+06  0.0      0.00  132705.665  9.430367e+05  3.560159e+08
newbalanceDest  6362620.0  1.224996e+06  3.674129e+06  0.0      0.00  214661.440  1.111909e+06  3.561793e+08
isFraud         6362620.0  1.290820e-03  3.590480e-02  0.0      0.00       0.000  0.000000e+00  1.000000e+00
isFlaggedFraud  6362620.0  2.514687e-06  1.585775e-03  0.0      0.00       0.000  0.000000e+00  1.000000e+00
```

## Najczęstsze wartości (kategoryczne, top 10 per kolumna – max 10 kolumn)
### type
```
type
CASH_OUT    2237500
PAYMENT     2151495
CASH_IN     1399284
TRANSFER     532909
DEBIT         41432
```

### nameOrig
```
nameOrig
C1902386530    3
C363736674     3
C545315117     3
C724452879     3
C1784010646    3
C1677795071    3
C1462946854    3
C1999539787    3
C2098525306    3
C400299098     3
```

### nameDest
```
nameDest
C1286084959    113
C985934102     109
C665576141     105
C2083562754    102
C248609774     101
C1590550415    101
C451111351      99
C1789550256     99
C1360767589     98
C1023714065     97
```
