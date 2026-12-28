# Deployment: ICD-10 coding assistant

Files
- `train_final.py` - trains the final model (clinical Spanish RoBERTa, paper recipe, 585 fit + 64 checkpoint notes, seed 42) and saves a self-contained `final_model/` folder.
- `space/` - everything that goes into the Hugging Face Space: `app.py`, `requirements.txt`, `README.md` (Space settings), and later the `model/` folder.

Steps
1. Kaggle (GPU T4, Internet on), with the CodiEsp data attached as before:
   `!git clone -b kaggle-cv-experiments https://github.com/jahnavi2306/medical-coding-bias-fix-.git`
   `!python medical-coding-bias-fix-/experiments/icd_experiments.py prep`
   `!python medical-coding-bias-fix-/deploy/train_final.py`
   Download `/kaggle/working/final_model/` (4 files: `model_fp16.pt`, `config.json`, `meta.json`, tokenizer files).
2. Create a Hugging Face Space (SDK: Gradio, hardware: CPU basic, free).
3. Upload the files from `space/` to the Space root, and the downloaded model files into a folder called `model/`.
4. Wait for the build (a few minutes). The app link is the project's live deployment.

Live demo (Streamlit Community Cloud): https://lcdoknaclhrvugffqx99dq.streamlit.app/
