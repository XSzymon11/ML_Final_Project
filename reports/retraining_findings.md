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
