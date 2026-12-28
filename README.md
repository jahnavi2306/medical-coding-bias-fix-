# Automated ICD-10 coding on CodiEsp: encoder choice and input language

Team research project (KIET, Department of Computer Science and Engineering (AI)).
Paper: *A Spanish Clinical Encoder Outperforms Translated-English Baselines for Automated ICD-10 Coding: A PLM-ICD Study on CodiEsp*.

**Live demo:** https://lcdoknaclhrvugffqx99dq.streamlit.app/ (research prototype, not for clinical use; the first load can take a minute)

## What this project does

Given a clinical note, the model predicts which of the 50 most frequent ICD-10 diagnosis codes apply (multi-label classification).
We keep the PLM-ICD architecture fixed (128-token chunks, pretrained encoder, label-wise attention) and change only the encoder and the
text language, so the effect of each can be measured on **CodiEsp** (Spanish clinical case reports with English machine translations).

Encoders compared: PubMedBERT (English translation), clinical Spanish RoBERTa, BETO (general Spanish) and XLM-RoBERTa (English and Spanish).
Controls: TF-IDF + logistic regression and a CAML-style network trained from scratch.

## Main results (CodiEsp, 50 codes)

| Setting | Model | Micro-F1 | Macro-F1 |
|---|---|---|---|
| 5-fold cross-validation, 649 notes (3-seed average) | Clinical Spanish RoBERTa, original Spanish | 0.880 | 0.864 |
| 5-fold cross-validation, 649 notes (3-seed average) | PubMedBERT on English translation (baseline) | 0.740 | 0.679 |
| Official test set (226 notes with a selected code, one seed) | Clinical Spanish RoBERTa | 0.882 | 0.864 |
| Official test set (one seed) | PubMedBERT baseline | 0.787 | 0.724 |

With XLM-RoBERTa held fixed, Spanish input beats the English translation by 7.0 micro-F1 points after 25 epochs.
Results apply to CodiEsp and the selected code sets only; they are not estimates for other datasets or the full ICD-10 vocabulary.
Full tables, confidence intervals, calibration and sibling-code analyses are in the paper.

## Repository layout

| Folder | Contents |
|---|---|
| `experiments/` | Cross-validation, official-test, TF-IDF, CAML-style, calibration and sibling-code scripts; saved logs in `experiments/results/` |
| `paper/` | LaTeX source of the paper, bibliography and figure scripts |
| `deploy/` | Final-model training script (`train_final.py`), the Streamlit app (`deploy/streamlit/`) and a Gradio version (`deploy/space/`) |
| `src/` | Early preprocessing and model files from the first version of the project |

## Reproducing the experiments (Kaggle)

1. Open `experiments/kaggle_runner.ipynb` on Kaggle with GPU (T4) and Internet on. CodiEsp is downloaded from Zenodo (record 3693570) if it is not attached.
2. `python experiments/icd_experiments.py prep` tokenises and caches the data.
3. `python experiments/icd_experiments.py train --configs base_en,long_es --seeds 42,100` trains the five folds (resumable).
4. `python experiments/icd_experiments.py report` writes metrics, bootstrap intervals and calibration results.
5. `experiments/official_test.py`, `tfidf_baseline.py`, `sibling_analysis.py` and `translation_test.py` produce the other analyses.

## Running the demo app

The app has a language switch. Spanish notes go to the clinical Spanish RoBERTa, English notes go to the PubMedBERT baseline.
The deployed app downloads the weights from Hugging Face model repositories named in the `MODEL_REPO` (Spanish) and
`MODEL_REPO_EN` (English, optional) settings. If `MODEL_REPO_EN` is not set, the app tells the user the English model is unavailable.
To train the weights yourself, run `deploy/train_final.py` (about 10 minutes on a T4) for Spanish and
`deploy/train_final.py --config base_en` (about 5 to 10 minutes) for English, then
`streamlit run deploy/streamlit/streamlit_app.py` with `MODEL_DIR` and `MODEL_DIR_EN` pointing at the saved folders.

## Notes

- Data: CodiEsp (CLEF eHealth 2020), https://zenodo.org/records/3693570. Not redistributed here.
- The paper's acknowledgment section describes how an AI assistant (Claude) was used for code, output interpretation, 30 translations and a first draft.
- This is a research prototype and not a medical device.
