"""
ICD-10 coding assistant (research prototype) - Streamlit app.
Model: clinical Spanish RoBERTa + PLM-ICD head, 50 CodiEsp diagnosis codes.
The weights are downloaded once from a (free, public) Hugging Face MODEL repo named in MODEL_REPO
(Streamlit secrets or environment variable), or read from ./model or MODEL_DIR when present.
"""
import html, json, os
import numpy as np
import streamlit as st
import torch, torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

st.set_page_config(page_title="ICD-10 coding assistant", page_icon="🩺", layout="wide")
HERE = os.path.dirname(os.path.abspath(__file__))


class PLM_ICD(nn.Module):
    def __init__(self, enc_config, n_labels, pad_id):
        super().__init__()
        self.encoder = AutoModel.from_config(enc_config)
        h = enc_config.hidden_size
        self.attention = nn.Linear(h, n_labels, bias=False)
        self.classifier = nn.Linear(h, n_labels)
        self.pad = pad_id

    def forward(self, ids):
        B, C, S = ids.shape
        flat = ids.reshape(-1, S)
        h = self.encoder(input_ids=flat, attention_mask=(flat != self.pad).long()).last_hidden_state.reshape(B, C * S, -1)
        sc = self.attention(h).masked_fill((ids.reshape(B, -1) == self.pad).unsqueeze(-1), -1e4)
        w = torch.softmax(sc.float(), dim=1)
        rep = torch.einsum("btl,bth->blh", w.to(h.dtype), h)
        return (self.classifier.weight.mul(rep).sum(2) + self.classifier.bias).float(), w


class Predictor:
    def __init__(self, model_dir, tokenizer=None):
        self.meta = json.load(open(os.path.join(model_dir, "meta.json")))
        self.codes = [c.upper() for c in self.meta["codes"]]
        self.S, self.C, self.pad = self.meta["chunk"], self.meta["max_chunks"], self.meta["pad_id"]
        self.tok = tokenizer or AutoTokenizer.from_pretrained(model_dir)
        self.model = PLM_ICD(AutoConfig.from_pretrained(model_dir), len(self.codes), self.pad)
        state = torch.load(os.path.join(model_dir, "model_fp16.pt"), map_location="cpu")
        self.model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in state.items()})
        del state
        self.model.eval()

    @torch.no_grad()
    def run(self, text):
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        n_total = len(ids); ids, offs = ids[: self.S * self.C], offs[: self.S * self.C]
        n_chunks = max(1, -(-len(ids) // self.S))
        arr = np.full((1, n_chunks, self.S), self.pad, dtype=np.int64)
        arr[0].reshape(-1)[: len(ids)] = ids
        logits, w = self.model(torch.tensor(arr))
        return torch.sigmoid(logits)[0].numpy(), w[0, : len(ids)].numpy(), offs, n_total


def find_model_dir():
    for d in (os.environ.get("MODEL_DIR"), os.path.join(HERE, "model")):
        if d and os.path.exists(os.path.join(d, "meta.json")):
            return d
    repo = os.environ.get("MODEL_REPO")
    if not repo:
        try:
            repo = st.secrets.get("MODEL_REPO")
        except Exception:
            repo = None
    if not repo:
        st.error("Model location not set. Add MODEL_REPO = \"<hf-username>/icd10-coding-model\" in the app's Secrets.")
        st.stop()
    from huggingface_hub import snapshot_download
    return snapshot_download(repo_id=repo)


@st.cache_resource(show_spinner="Loading the model (first start takes a minute)...")
def get_predictor():
    return Predictor(find_model_dir())


EXAMPLES = {
    "Example 1: fever and lymph nodes (invented)":
        "Paciente de 45 años que consulta por fiebre de tres semanas de evolución, pérdida de peso y sudoración nocturna. "
        "A la exploración se palpan adenopatías cervicales y axilares de consistencia elástica. "
        "La ecografía muestra múltiples ganglios aumentados de tamaño. Se solicita biopsia ganglionar.",
    "Example 2: abdominal pain (invented)":
        "Mujer de 62 años con dolor abdominal en fosa ilíaca derecha, náuseas y vómitos desde hace 24 horas. "
        "Presenta defensa abdominal y signo de Blumberg positivo. La analítica muestra leucocitosis con neutrofilia. "
        "La tomografía computarizada confirma apendicitis aguda y se realiza apendicectomía urgente.",
    "Example 3: cough and breathlessness (invented)":
        "Varón de 70 años, fumador, con tos productiva y disnea progresiva. La radiografía de tórax muestra un infiltrado "
        "en lóbulo inferior derecho. Se diagnostica neumonía y se inicia tratamiento antibiótico. "
        "Como antecedentes presenta hipertensión arterial y diabetes mellitus tipo 2.",
}
NONE = "(none)"


def highlight(text, offs, w):
    if len(w) == 0:
        return html.escape(text)
    hi, mid = np.quantile(w, 0.95), np.quantile(w, 0.85)
    out, pos = [], 0
    for (a, b), x in zip(offs, w):
        if b <= a:
            continue
        if a > pos:
            out.append(html.escape(text[pos:a]))
        piece = html.escape(text[a:b])
        if x >= hi:
            piece = f'<mark style="background:#f59e0b;color:#000;padding:0 1px">{piece}</mark>'
        elif x >= mid:
            piece = f'<mark style="background:#fde68a;color:#000;padding:0 1px">{piece}</mark>'
        out.append(piece); pos = b
    out.append(html.escape(text[pos:]))
    return "".join(out).replace("\n", "<br>")


def load_example():
    k = st.session_state.get("example", NONE)
    if k != NONE:
        st.session_state["note"] = EXAMPLES[k]


st.title("🩺 ICD-10 coding assistant")
st.caption("Paste a Spanish clinical note, get suggested ICD-10 diagnosis codes with probabilities.")
st.warning("**Research prototype. Not a medical device and not for clinical use.** Do not paste real patient data. "
           "Codes are suggestions from a statistical model and must be checked by a qualified coder.")

tab_pred, tab_about = st.tabs(["Predict", "About the model"])
with tab_pred:
    left, right = st.columns(2, gap="large")
    with left:
        st.selectbox("Try an example (invented text)", [NONE] + list(EXAMPLES), key="example", on_change=load_example)
        note = st.text_area("Clinical note (Spanish)", key="note", height=280, placeholder="Pegue aquí la nota clínica...")
        thr = st.slider("Decision threshold", 0.05, 0.95, 0.5, 0.05,
                        help="A code is suggested when its probability is at or above this value. 0.5 is the setting used in the paper.")
        go = st.button("Predict codes", type="primary")
    if go:
        text = (note or "").strip()
        if len(text) < 20:
            st.error("Please paste a clinical note of at least a couple of sentences (Spanish works best).")
        elif len(text) > 20000:
            st.error("This note is too long for the demo (limit 20,000 characters).")
        else:
            with st.spinner("Reading the note..."):
                P = get_predictor()
                probs, att, offs, n_total = P.run(text)
            st.session_state["res"] = dict(text=text, probs=probs, att=att, offs=offs, n_total=n_total, thr=thr)
    res = st.session_state.get("res")
    with right:
        if not res:
            st.info("Results appear here.")
        else:
            P = get_predictor(); probs = res["probs"]; order = np.argsort(-probs)
            pred = [(P.codes[i], float(probs[i])) for i in order if probs[i] >= res["thr"]]
            if pred:
                st.subheader(f"{len(pred)} code(s) at or above {res['thr']:.2f}")
            else:
                st.subheader(f"No code reaches {res['thr']:.2f}")
            if res["n_total"] > P.S * P.C:
                st.caption(f"The note has {res['n_total']} tokens; only the first {P.S * P.C} were read.")
            st.caption("Probabilities are raw model outputs (not calibrated); this model tends to be slightly overconfident.")
            import pandas as pd
            top = pd.DataFrame({"code": [P.codes[i] for i in order[:10]], "probability": [float(probs[i]) for i in order[:10]]}).set_index("code")
            import altair as alt
            top = top.reset_index()
            st.altair_chart(alt.Chart(top).mark_bar().encode(
                x=alt.X("probability:Q", scale=alt.Scale(domain=[0, 1]), title="Probability"),
                y=alt.Y("code:N", sort=None, title=None),
                tooltip=["code", alt.Tooltip("probability:Q", format=".3f")]).properties(height=280), width="stretch")
            if pred:
                st.dataframe(pd.DataFrame(pred, columns=["ICD-10 code", "Probability"]), hide_index=True,
                             column_config={"Probability": st.column_config.NumberColumn(format="%.3f")})
    if res:
        st.subheader("Which words mattered?")
        P = get_predictor(); probs = res["probs"]; order = np.argsort(-probs)
        choices = [P.codes[i] for i in order if probs[i] >= res["thr"]] or [P.codes[order[0]]]
        code = st.selectbox("Show the words that drove this code", choices)
        j = P.codes.index(code)
        st.markdown(highlight(res["text"], res["offs"], res["att"][:, j]), unsafe_allow_html=True)
        st.caption("Dark = strongest attention, light = some attention. Attention is a hint about what the model used, not proof of why it decided.")

with tab_about:
    st.markdown("""
## What this is
A prototype that reads a **Spanish clinical note** and suggests which of **50 ICD-10 diagnosis codes** apply.
It is the model from our paper, *A Spanish Clinical Encoder Outperforms Translated-English Baselines for Automated ICD-10 Coding: A PLM-ICD Study on CodiEsp*.

## How it works
1. The note is split into blocks of 128 tokens (up to 10 blocks).
2. A clinical Spanish RoBERTa encoder reads every block.
3. **Label-wise attention**: each code picks the words that matter for it.
4. A classifier turns that into one probability per code. Codes at or above the threshold (default 0.5) are suggested.

## What it can and cannot do
- It only knows **50 codes**, which cover about 29% of all code assignments in CodiEsp (86.5% of notes contain at least one).
- Trained on 649 CodiEsp case reports. It may behave very differently on real hospital notes or other languages.
- It was **not** tested on other datasets, and it is not a replacement for a human coder.

## Honest numbers (CodiEsp)
| | Micro-F1 | Macro-F1 |
|---|---|---|
| Cross-validation, this model (3-seed average) | 0.880 | 0.864 |
| Cross-validation, English PubMedBERT baseline | 0.740 | 0.679 |
| Official test set, this model | 0.882 | 0.864 |
| Official test set, English baseline | 0.787 | 0.724 |
""")
