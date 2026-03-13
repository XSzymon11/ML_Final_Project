# Tabular EDA (light)

## Podstawy
- rows: **614**
- cols: **13**

## Typy kolumn
```
Loan_ID               object
Gender                object
Married               object
Dependents            object
Education             object
Self_Employed         object
ApplicantIncome        int64
CoapplicantIncome    float64
LoanAmount           float64
Loan_Amount_Term     float64
Credit_History       float64
Property_Area         object
Loan_Status           object
```

## Braki danych (top 30)
```
Credit_History      8.14
Self_Employed       5.21
LoanAmount          3.58
Dependents          2.44
Loan_Amount_Term    2.28
Gender              2.12
Married             0.49
```

## Statystyki numeryczne (describe)
```
                   count         mean          std    min     25%     50%      75%      max
ApplicantIncome    614.0  5403.459283  6109.041673  150.0  2877.5  3812.5  5795.00  81000.0
CoapplicantIncome  614.0  1621.245798  2926.248369    0.0     0.0  1188.5  2297.25  41667.0
LoanAmount         592.0   146.412162    85.587325    9.0   100.0   128.0   168.00    700.0
Loan_Amount_Term   600.0   342.000000    65.120410   12.0   360.0   360.0   360.00    480.0
Credit_History     564.0     0.842199     0.364878    0.0     1.0     1.0     1.00      1.0
```

## Najczęstsze wartości (kategoryczne, top 10 per kolumna – max 10 kolumn)
### Loan_ID
```
Loan_ID
LP001002    1
LP002328    1
LP002305    1
LP002308    1
LP002314    1
LP002315    1
LP002317    1
LP002318    1
LP002319    1
LP002332    1
```

### Gender
```
Gender
Male      489
Female    112
nan        13
```

### Married
```
Married
Yes    398
No     213
nan      3
```

### Dependents
```
Dependents
0      345
1      102
2      101
3+      51
nan     15
```

### Education
```
Education
Graduate        480
Not Graduate    134
```

### Self_Employed
```
Self_Employed
No     500
Yes     82
nan     32
```

### Property_Area
```
Property_Area
Semiurban    233
Urban        202
Rural        179
```

### Loan_Status
```
Loan_Status
Y    422
N    192
```
