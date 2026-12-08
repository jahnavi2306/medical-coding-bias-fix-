# Medical Coding Bias Fix

Project repo for automated ICD-10 coding bias correction and calibration research.

## Experiments (Kaggle)

`experiments/icd_experiments.py` runs 5-fold cross-validation on the 649 CodiEsp notes (train + dev, top-50 ICD-10 codes)
and compares the PLM-ICD baseline (`base_en`) with a longer, scheduled recipe (`long_en`), a Spanish clinical encoder (`long_es`)
and ensembles. It reports micro/macro-F1, average precision, ECE/Brier with temperature scaling and paired-bootstrap intervals.
Run it with `experiments/kaggle_runner.ipynb` (GPU on, Internet on). Finished folds are cached, so runs can be resumed.

`experiments/tfidf_baseline.py` adds a classical TF-IDF + logistic-regression baseline on the same notes and folds
(run it after `icd_experiments.py prep`; `report` then includes it as `tfidf_en`).
