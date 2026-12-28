---
title: ICD-10 Coding Assistant
emoji: 🩺
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
short_description: Spanish clinical note to ICD-10 code suggestions (research prototype)
---

# ICD-10 coding assistant (research prototype)

Paste a Spanish clinical note and get suggested ICD-10 diagnosis codes (50 codes) with probabilities,
plus a highlight of the words that mattered for each code.

Model: clinical Spanish RoBERTa with a PLM-ICD head, trained on 649 CodiEsp case reports.
CodiEsp results: micro-F1 0.882 / macro-F1 0.864 on the official test set (paper: *A Spanish Clinical Encoder Outperforms Translated-English Baselines for Automated ICD-10 Coding: A PLM-ICD Study on CodiEsp*).

**Not a medical device. Not for clinical use. Do not enter real patient data.**

Code: https://github.com/jahnavi2306/medical-coding-bias-fix-
