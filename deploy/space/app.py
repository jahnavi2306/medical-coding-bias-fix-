"""
ICD-10 coding assistant (research prototype) - Gradio app for a Hugging Face Space.

Model: clinical Spanish RoBERTa + PLM-ICD head (chunks of 128 tokens, label-wise attention), 50 CodiEsp diagnosis codes.
Everything the app needs is in ./model (weights, encoder config, tokenizer, code list), so it starts without downloads.
"""
import json, os
import numpy as np
import torch, torch.nn as nn
import gradio as gr
from transformers import AutoConfig, AutoModel, AutoTokenizer

MODEL_DIR = os.environ.get("MODEL_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "model"))
torch.set_num_threads(max(1, os.cpu_count() or 1))


# ------------------------------------------------------------------------------------------------ model
class PLM_ICD(nn.Module):
    """Same layout as in the experiments: encoder -> label-wise attention -> one logit per code."""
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
        w = torch.softmax(sc.float(), dim=1)                                  # (B, tokens, codes)
        rep = torch.einsum("btl,bth->blh", w.to(h.dtype), h)
        return (self.classifier.weight.mul(rep).sum(2) + self.classifier.bias).float(), w


class Predictor:
    def __init__(self, model_dir=MODEL_DIR, tokenizer=None):
        self.meta = json.load(open(os.path.join(model_dir, "meta.json")))
        self.codes = self.meta["codes"]; self.S = self.meta["chunk"]; self.C = self.meta["max_chunks"]
        self.pad = self.meta["pad_id"]
        self.tok = tokenizer or AutoTokenizer.from_pretrained(model_dir)
        self.model = PLM_ICD(AutoConfig.from_pretrained(model_dir), len(self.codes), self.pad)
        state = torch.load(os.path.join(model_dir, "model_fp16.pt"), map_location="cpu")
        self.model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in state.items()})
        self.model.eval()

    @torch.no_grad()
    def run(self, text):
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        n_total = len(ids); ids, offs = ids[: self.S * self.C], offs[: self.S * self.C]
        n_chunks = max(1, -(-len(ids) // self.S))                              # drop all-padding chunks: same result, faster
        arr = np.full((1, n_chunks, self.S), self.pad, dtype=np.int64)
        arr[0].reshape(-1)[: len(ids)] = ids
        logits, w = self.model(torch.tensor(arr))
        return torch.sigmoid(logits)[0].numpy(), w[0, : len(ids)].numpy(), offs, n_total


# ------------------------------------------------------------------------------------------------ examples (invented, not from CodiEsp)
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
DISCLAIMER = ("**Research prototype. Not a medical device and not for clinical use.** Do not paste real patient data. "
              "Codes are suggestions from a statistical model and must be checked by a qualified coder.")

predictor = None
def get_predictor():
    global predictor
    if predictor is None:
        predictor = Predictor()
    return predictor


# ------------------------------------------------------------------------------------------------ app logic
def analyse(text, threshold):
    text = (text or "").strip()
    if len(text) < 20:
        raise gr.Error("Please paste a clinical note of at least a couple of sentences (Spanish works best).")
    if len(text) > 20000:
        raise gr.Error("This note is too long for the demo (limit 20,000 characters).")
    P = get_predictor()
    probs, att, offs, n_total = P.run(text)
    order = np.argsort(-probs)
    top = {P.codes[i].upper(): float(probs[i]) for i in order[:10]}
    pred = [(P.codes[i].upper(), round(float(probs[i]), 3)) for i in order if probs[i] >= threshold]
    if pred:
        head = f"### {len(pred)} code(s) at or above {threshold:.2f}"
    else:
        head = f"### No code reaches {threshold:.2f}. The model sees none of its 50 codes with enough confidence."
    notes = []
    if n_total > P.S * P.C:
        notes.append(f"The note has {n_total} tokens; only the first {P.S * P.C} were read.")
    notes.append("Probabilities are raw model outputs (not calibrated); this model tends to be slightly overconfident.")
    msg = head + "\n\n" + " ".join(notes)
    choices = [c for c, _ in pred] or [P.codes[order[0]].upper()]
    state = dict(text=text, att=att, offs=offs)
    return msg, top, [[c, p, "yes"] for c, p in pred], gr.update(choices=choices, value=choices[0]), state, explain(choices[0], state)


def explain(code, state):
    if not state or not code:
        return []
    P = get_predictor(); j = [c.upper() for c in P.codes].index(code)
    w = state["att"][:, j]; text, offs = state["text"], state["offs"]
    if len(w) == 0:
        return [(text, None)]
    hi, mid = np.quantile(w, 0.95), np.quantile(w, 0.85)
    segs, pos = [], 0
    for (a, b), x in zip(offs, w):
        if b <= a:
            continue
        if a > pos:
            segs.append((text[pos:a], None))
        segs.append((text[a:b], "strong" if x >= hi else ("some" if x >= mid else None)))
        pos = b
    if pos < len(text):
        segs.append((text[pos:], None))
    merged = []                                                  # join neighbouring pieces with the same label
    for t, l in segs:
        if merged and merged[-1][1] == l:
            merged[-1] = (merged[-1][0] + t, l)
        else:
            merged.append((t, l))
    return merged


ABOUT = """
## What this is
A prototype that reads a **Spanish clinical note** and suggests which of **50 ICD-10 diagnosis codes** apply.
It is the model from our paper, *A Spanish Clinical Encoder Outperforms Translated-English Baselines for Automated ICD-10 Coding: A PLM-ICD Study on CodiEsp*.

## How it works
1. The note is split into blocks of 128 tokens (up to 10 blocks).
2. A clinical Spanish RoBERTa encoder reads every block.
3. **Label-wise attention**: each code picks the words that matter for it.
4. A classifier turns that into one probability per code. Codes at or above the threshold (default 0.5) are suggested.

The highlighted text shows the words the model attended to most for the selected code. Attention is a hint about what the model used, not a proof of why it decided.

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
"""

CSS = ".gradio-container {max-width: 1100px !important; margin: auto}"

with gr.Blocks(title="ICD-10 coding assistant (research prototype)") as demo:
    gr.Markdown("# ICD-10 coding assistant\nPaste a Spanish clinical note, get suggested ICD-10 diagnosis codes with probabilities.")
    gr.Markdown(DISCLAIMER)
    state = gr.State()
    with gr.Tabs():
        with gr.Tab("Predict"):
            with gr.Row():
                with gr.Column(scale=5):
                    ex = gr.Dropdown(list(EXAMPLES), label="Try an example (invented text)", value=None)
                    note = gr.Textbox(label="Clinical note (Spanish)", lines=11, placeholder="Pegue aquí la nota clínica...")
                    thr = gr.Slider(0.05, 0.95, value=0.5, step=0.05, label="Decision threshold",
                                    info="A code is suggested when its probability is at or above this value. 0.5 is the setting used in the paper.")
                    with gr.Row():
                        go = gr.Button("Predict codes", variant="primary")
                        clear = gr.Button("Clear")
                with gr.Column(scale=5):
                    summary = gr.Markdown("Results appear here.")
                    top = gr.Label(label="Top 10 codes by probability", num_top_classes=10)
                    table = gr.Dataframe(headers=["ICD-10 code", "Probability", "Suggested"], label="Suggested codes", interactive=False)
            gr.Markdown("### Which words mattered?")
            sel = gr.Dropdown(label="Show the words that drove this code", choices=[])
            hl = gr.HighlightedText(label="Attention for the selected code", combine_adjacent=False, show_legend=True,
                                    color_map={"strong": "#f59e0b", "some": "#fde68a"})
        with gr.Tab("About the model"):
            gr.Markdown(ABOUT)
    ex.change(lambda k: EXAMPLES.get(k, ""), ex, note)
    go.click(analyse, [note, thr], [summary, top, table, sel, state, hl])
    sel.change(explain, [sel, state], hl)
    clear.click(lambda: ("", None, "Results appear here.", None, [], gr.update(choices=[], value=None), None, []),
                None, [note, ex, summary, top, table, sel, state, hl])

if __name__ == "__main__":
    demo.launch(css=CSS)
