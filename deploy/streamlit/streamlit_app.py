"""
ICD-10 Code Assistant (research prototype) - Streamlit app.
Model: clinical Spanish RoBERTa + PLM-ICD head, 50 CodiEsp diagnosis codes.
The weights are downloaded once from a (free, public) Hugging Face MODEL repo named in MODEL_REPO
(Streamlit secrets or environment variable), or read from ./model or MODEL_DIR when present.
Two models: Spanish notes -> clinical Spanish RoBERTa (MODEL_REPO); English notes -> PubMedBERT baseline (MODEL_REPO_EN).
Only one model is kept in memory at a time. Optional: TRANSLATE_LIVE = "0" (secret or env) turns off the on-demand Spanish->English translation of pasted notes.
"""
import html, json, os, re
import numpy as np
import streamlit as st
import torch, torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

st.set_page_config(page_title="ICD-10 Code Assistant", page_icon="⚕", layout="wide", initial_sidebar_state="collapsed")
HERE = os.path.dirname(os.path.abspath(__file__))
TRANSLATOR = "Helsinki-NLP/opus-mt-es-en"


# ------------------------------------------------------------------------------------------------ model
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
        return dict(probs=torch.sigmoid(logits)[0].numpy(), att=w[0, : len(ids)].numpy(), offs=offs,
                    n_total=n_total, n_used=len(ids), n_chunks=n_chunks)


def setting(name, default=None):
    v = os.environ.get(name)
    if v is None:
        try:
            v = st.secrets.get(name)
        except Exception:
            v = None
    return default if v is None else v


LANGS = {
    "es": dict(label="Spanish", model="Clinical Spanish RoBERTa", repo="MODEL_REPO", env="MODEL_DIR", local="model"),
    "en": dict(label="English", model="PubMedBERT (English baseline)", repo="MODEL_REPO_EN", env="MODEL_DIR_EN", local="model_en"),
}


def model_source(lang):
    """Return a local folder or a HF repo id for this language, or None when it is not configured."""
    cfg = LANGS[lang]
    for d in (os.environ.get(cfg["env"]), os.path.join(HERE, cfg["local"])):
        if d and os.path.exists(os.path.join(d, "meta.json")):
            return ("dir", d)
    repo = setting(cfg["repo"])
    return ("repo", repo) if repo else None


def find_model_dir(lang):
    src = model_source(lang)
    if src is None:
        st.error(f"Model location not set. Add {LANGS[lang]['repo']} = \"<hf-username>/<model-repo>\" in the app's Secrets.")
        st.stop()
    if src[0] == "dir":
        return src[1]
    from huggingface_hub import snapshot_download
    return snapshot_download(repo_id=src[1])


@st.cache_resource(max_entries=1, show_spinner="Loading the model. The first start takes a minute...")
def get_predictor(lang="es"):
    return Predictor(find_model_dir(lang))


@st.cache_resource(show_spinner="Loading the translation model (first use only)...")
def get_translator():
    from transformers import MarianMTModel, MarianTokenizer
    tok = MarianTokenizer.from_pretrained(TRANSLATOR)
    model = MarianMTModel.from_pretrained(TRANSLATOR).eval()
    return tok, model


def translate_es_en(text, max_sentences=40):
    """Machine translation for reading only; the classifier always reads the Spanish original."""
    tok, model = get_translator()
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()][:max_sentences]
    out = []
    with torch.no_grad():
        for i in range(0, len(sents), 8):
            batch = tok(sents[i:i + 8], return_tensors="pt", padding=True, truncation=True, max_length=256)
            gen = model.generate(**batch, num_beams=2, max_new_tokens=256)
            out += tok.batch_decode(gen, skip_special_tokens=True)
    return " ".join(out)


# ------------------------------------------------------------------------------------------------ examples (invented, not from CodiEsp)
EXAMPLES = {
    "Fever and enlarged lymph nodes": (
        "Paciente de 45 años que consulta por fiebre de tres semanas de evolución, pérdida de peso y sudoración nocturna. "
        "A la exploración se palpan adenopatías cervicales y axilares de consistencia elástica. "
        "La ecografía muestra múltiples ganglios aumentados de tamaño. Se solicita biopsia ganglionar.",
        "A 45-year-old patient presents with fever of three weeks' duration, weight loss and night sweats. "
        "On examination, cervical and axillary lymphadenopathy of elastic consistency is palpable. "
        "Ultrasound shows multiple enlarged lymph nodes. A lymph node biopsy is requested."),
    "Acute abdominal pain": (
        "Mujer de 62 años con dolor abdominal en fosa ilíaca derecha, náuseas y vómitos desde hace 24 horas. "
        "Presenta defensa abdominal y signo de Blumberg positivo. La analítica muestra leucocitosis con neutrofilia. "
        "La tomografía computarizada confirma apendicitis aguda y se realiza apendicectomía urgente.",
        "A 62-year-old woman with abdominal pain in the right iliac fossa, nausea and vomiting for 24 hours. "
        "She has abdominal guarding and a positive Blumberg sign. Laboratory tests show leukocytosis with neutrophilia. "
        "Computed tomography confirms acute appendicitis and an urgent appendectomy is performed."),
    "Cough and breathlessness": (
        "Varón de 70 años, fumador, con tos productiva y disnea progresiva. La radiografía de tórax muestra un infiltrado "
        "en lóbulo inferior derecho. Se diagnostica neumonía y se inicia tratamiento antibiótico. "
        "Como antecedentes presenta hipertensión arterial y diabetes mellitus tipo 2.",
        "A 70-year-old male smoker with productive cough and progressive dyspnea. A chest X-ray shows an infiltrate "
        "in the right lower lobe. Pneumonia is diagnosed and antibiotic treatment is started. "
        "His history includes arterial hypertension and type 2 diabetes mellitus."),
}
NONE = "Choose an example..."
TRANSLATION_BY_TEXT = {es: en for es, en in EXAMPLES.values()}


# ------------------------------------------------------------------------------------------------ style
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600&display=swap');
:root{--bg:#070b16;--panel:#0e1527;--panel2:#131c33;--line:#1f2a47;--text:#e8eefc;--muted:#8d9bbd;--accent:#2dd4bf;--accent2:#6366f1;--warn:#f59e0b}
html,body,[class*="css"],.stApp{font-family:'Inter',system-ui,sans-serif!important}
.stApp{background:radial-gradient(1200px 600px at 12% -10%,rgba(99,102,241,.16),transparent 60%),radial-gradient(900px 500px at 95% 0%,rgba(45,212,191,.12),transparent 55%),var(--bg)!important;color:var(--text)}
#MainMenu,footer{visibility:hidden}
header[data-testid="stHeader"]{background:transparent}
.block-container{max-width:1240px;padding-top:1.6rem;padding-bottom:4rem}
.hero{padding:34px 38px;border:1px solid var(--line);border-radius:20px;background:linear-gradient(135deg,rgba(99,102,241,.18),rgba(45,212,191,.08) 60%,rgba(14,21,39,.6));position:relative;overflow:hidden}
.hero:after{content:"";position:absolute;right:-60px;top:-60px;width:260px;height:260px;border-radius:50%;background:radial-gradient(circle,rgba(45,212,191,.25),transparent 70%)}
.eyebrow{font-size:12px;letter-spacing:.16em;text-transform:uppercase;color:var(--accent);font-weight:600}
.hero h1{font-size:44px;line-height:1.08;font-weight:800;margin:8px 0 10px;letter-spacing:-.02em;color:#fff}
.hero p{color:#b7c3e0;font-size:16px;max-width:760px;margin:0 0 18px}
.badge{display:inline-block;margin:0 8px 8px 0;padding:6px 12px;border-radius:999px;border:1px solid var(--line);background:rgba(14,21,39,.7);font-size:12.5px;color:#cfd8f1;font-weight:500}
.badge b{color:var(--accent);font-weight:700}
.notice{margin:14px 0 6px;padding:10px 14px;border-radius:12px;border:1px solid rgba(245,158,11,.35);background:rgba(245,158,11,.07);color:#f6d79a;font-size:13px}
.card{border:1px solid var(--line);border-radius:16px;background:linear-gradient(180deg,var(--panel2),var(--panel));padding:20px 22px;margin-bottom:16px}
.sechead{margin:6px 0 10px}.sechead h3{margin:0;font-size:17px;font-weight:700;color:#fff}.sechead .sub{color:var(--muted);font-size:13px;margin-top:2px}
.card h3{margin:0 0 4px;font-size:15px;font-weight:700;color:#fff;letter-spacing:.01em}
.card .sub{color:var(--muted);font-size:13px;margin-bottom:12px}
.tiles{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:16px}
.tile{border:1px solid var(--line);border-radius:14px;background:var(--panel);padding:14px 16px}
.tile .k{font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:.06em;font-weight:600;white-space:nowrap}
.tile .v{font-size:26px;font-weight:800;color:#fff;margin-top:2px;letter-spacing:-.01em}
.tile .v small{font-size:13px;color:var(--muted);font-weight:600}
.row{display:grid;grid-template-columns:78px 1fr 62px;align-items:center;gap:12px;padding:7px 0}
.row .code{font-family:'JetBrains Mono',monospace;font-weight:600;font-size:14px;color:#dbe5ff}
.row.off .code{color:#6b7898}
.track{position:relative;height:10px;border-radius:999px;background:#0a1020;border:1px solid var(--line)}
.fill{height:100%;border-radius:999px;background:linear-gradient(90deg,var(--accent2),var(--accent))}
.row.off .fill{background:#33405f}
.thr{position:absolute;top:-4px;bottom:-4px;width:2px;background:#f59e0b;border-radius:2px;opacity:.9}
.pct{text-align:right;font-variant-numeric:tabular-nums;font-weight:600;color:#fff;font-size:14px}
.row.off .pct{color:#6b7898}
.legend{display:flex;gap:14px;align-items:center;color:var(--muted);font-size:12px;margin-top:8px}
.legend i{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px;vertical-align:-1px}
.textpane{font-size:15.5px;line-height:1.85;color:#d7e0f6;border:1px solid var(--line);border-radius:12px;background:#0a1020;padding:16px 18px;min-height:150px}
.textpane .tag{display:block;font-size:11px;letter-spacing:.12em;text-transform:uppercase;color:var(--accent);font-weight:700;margin-bottom:8px}
.textpane mark{padding:1px 2px;border-radius:4px}
.gradient{height:8px;border-radius:999px;background:linear-gradient(90deg,rgba(45,212,191,.12),rgba(45,212,191,.95));width:180px;display:inline-block;vertical-align:middle}
.steps{display:grid;grid-template-columns:repeat(5,1fr);gap:12px;margin:8px 0 6px}
.step{border:1px solid var(--line);border-radius:14px;background:var(--panel);padding:14px}
.step .n{width:26px;height:26px;border-radius:50%;background:linear-gradient(135deg,var(--accent2),var(--accent));color:#04121a;font-weight:800;font-size:13px;display:flex;align-items:center;justify-content:center;margin-bottom:8px}
.step b{display:block;color:#fff;font-size:14px;margin-bottom:3px}
.step span{color:var(--muted);font-size:12.5px;line-height:1.45}
table.res{width:100%;border-collapse:collapse;font-size:14px}
table.res th{color:var(--muted);text-align:left;font-weight:600;font-size:12px;text-transform:uppercase;letter-spacing:.08em;padding:8px 10px;border-bottom:1px solid var(--line)}
table.res td{padding:10px;border-bottom:1px solid var(--line);color:#dbe5ff}
table.res tr.best td{color:#fff;font-weight:700}
table.res td.num{font-variant-numeric:tabular-nums;text-align:right}
.stTabs [data-baseweb="tab-list"]{gap:6px;border-bottom:1px solid var(--line)}
.stTabs [data-baseweb="tab"]{height:44px;padding:0 16px;color:var(--muted);font-weight:600}
.stTabs [aria-selected="true"]{color:#fff!important}
div[data-testid="stTextArea"] textarea{background:#0a1020!important;border:1px solid var(--line)!important;border-radius:12px!important;color:#e8eefc!important;font-size:15px!important;line-height:1.6!important}
div[data-baseweb="select"]>div{background:#0a1020!important;border-color:var(--line)!important;border-radius:10px!important}
.stButton>button{border-radius:12px;font-weight:700;border:1px solid var(--line);padding:.55rem 1.2rem}
.stButton>button[kind="primary"]{background:linear-gradient(135deg,var(--accent2),#22b8a7);border:0;color:#fff;box-shadow:0 8px 24px rgba(45,212,191,.18)}
.stButton>button[kind="primary"]:hover{filter:brightness(1.08)}
.empty{border:1px dashed var(--line);border-radius:16px;padding:46px 24px;text-align:center;color:var(--muted)}
.empty b{display:block;color:#fff;font-size:18px;margin-bottom:6px}
@media(max-width:900px){.tiles{grid-template-columns:repeat(2,1fr)}.steps{grid-template-columns:1fr 1fr}.hero h1{font-size:32px}.hero{padding:24px}}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ------------------------------------------------------------------------------------------------ rendering helpers
def code_rows(P, probs, thr, n=10):
    order = np.argsort(-probs)[:n]
    rows = []
    for i in order:
        p = float(probs[i]); on = p >= thr
        rows.append(f'<div class="row {"on" if on else "off"}"><div class="code">{html.escape(P.codes[i])}</div>'
                    f'<div class="track"><div class="fill" style="width:{max(p * 100, 0.8):.1f}%"></div>'
                    f'<div class="thr" style="left:{thr * 100:.1f}%"></div></div><div class="pct">{p * 100:.1f}%</div></div>')
    return "".join(rows)


def highlight(text, offs, w):
    if len(w) == 0:
        return html.escape(text)
    top = float(w.max()) or 1.0
    out, pos = [], 0
    for (a, b), x in zip(offs, w):
        if b <= a:
            continue
        if a > pos:
            out.append(html.escape(text[pos:a]))
        piece = html.escape(text[a:b]); r = float(x) / top
        if r >= 0.12:
            alpha = min(0.92, 0.10 + 0.82 * r ** 0.6)
            fg = "#04121a" if alpha > 0.5 else "#e8eefc"
            piece = f'<mark style="background:rgba(45,212,191,{alpha:.2f});color:{fg}">{piece}</mark>'
        out.append(piece); pos = b
    out.append(html.escape(text[pos:]))
    return "".join(out).replace("\n", "<br>")


def on_example():
    k = st.session_state.get("example", NONE)
    if k in EXAMPLES:
        st.session_state["note"] = EXAMPLES[k][0 if st.session_state.get("lang", "es") == "es" else 1]
        st.session_state.pop("res", None); st.session_state.pop("translation", None)


def on_lang():
    st.session_state.pop("res", None); st.session_state.pop("translation", None)
    on_example()


# ------------------------------------------------------------------------------------------------ page
st.markdown("""
<div class="hero">
  <div class="eyebrow">Clinical NLP &middot; Research prototype</div>
  <h1>ICD-10 Code Assistant</h1>
  <p>Paste a Spanish clinical note and see which diagnosis codes the model suggests, how confident it is,
  and which words it relied on.</p>
  <span class="badge">Spanish: clinical RoBERTa</span><span class="badge">English: PubMedBERT</span><span class="badge">PLM-ICD with label-wise attention</span>
  <span class="badge">50 CodiEsp codes</span><span class="badge">Official test micro-F1 <b>0.882</b></span>
</div>
<div class="notice"><b>Research prototype, not a medical device.</b> Not for clinical use. Do not paste real patient data.
Suggestions must be checked by a qualified coder.</div>
""", unsafe_allow_html=True)

tab_run, tab_how, tab_evi = st.tabs(["Analyse a note", "How it works", "Evidence and limits"])

with tab_run:
    left, right = st.columns([5, 6], gap="large")
    with left:
        st.markdown('<div class="sechead"><h3>Clinical note</h3><div class="sub">Pick the language of your note. The examples are invented.</div></div>',
                    unsafe_allow_html=True)
        lang = st.radio("Note language", ["es", "en"], key="lang", horizontal=True, on_change=on_lang,
                        format_func=lambda k: f"{LANGS[k]['label']}  ·  {LANGS[k]['model']}", label_visibility="collapsed")
        st.selectbox("Example", [NONE] + list(EXAMPLES), key="example", on_change=on_example, label_visibility="collapsed")
        note = st.text_area("Clinical note (Spanish)", key="note", height=250, label_visibility="collapsed",
                            placeholder="Pegue aquí la nota clínica..." if lang == "es" else "Paste the clinical note here...")
        thr = st.slider("Decision threshold", 0.05, 0.95, 0.5, 0.05,
                        help="A code is suggested when its probability is at or above this value. 0.5 is the setting used in the paper.")
        go = st.button("Analyse note", type="primary")

    if go:
        text = (note or "").strip()
        if len(text) < 20:
            st.error("Please paste a clinical note of at least a couple of sentences.")
        elif len(text) > 20000:
            st.error("This note is too long for the demo (limit 20,000 characters).")
        elif model_source(lang) is None:
            st.error(f"The {LANGS[lang]['label']} model is not available in this deployment.")
        else:
            with st.spinner("Reading the note..."):
                r = get_predictor(lang).run(text)
            r.update(text=text, thr=thr, lang=lang)
            st.session_state["res"] = r
            st.session_state["translation"] = TRANSLATION_BY_TEXT.get(text) if lang == "es" else None

    res = st.session_state.get("res")
    with right:
        if not res:
            st.markdown('<div class="empty"><b>Results appear here</b>Pick an example or paste a note, then press Analyse note.</div>',
                        unsafe_allow_html=True)
        else:
            P = get_predictor(res["lang"]); probs = res["probs"]; order = np.argsort(-probs)
            n_pred = int((probs >= thr).sum())
            res["thr"] = thr
            st.markdown(f'<div style="margin:0 0 10px"><span class="badge">Model: <b>{LANGS[res["lang"]]["model"]}</b></span></div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="tiles">'
                f'<div class="tile"><div class="k">Codes suggested</div><div class="v">{n_pred}<small> / 50</small></div></div>'
                f'<div class="tile"><div class="k">Top confidence</div><div class="v">{probs.max() * 100:.1f}<small>%</small></div></div>'
                f'<div class="tile"><div class="k">Tokens read</div><div class="v">{res["n_used"]}</div></div>'
                f'<div class="tile"><div class="k">Chunks</div><div class="v">{res["n_chunks"]}<small> x 128</small></div></div>'
                f'</div>'
                f'<div class="card"><h3>Top 10 codes by probability</h3>'
                f'<div class="sub">Coloured bars are at or above the threshold (orange line). Grey bars are below it.</div>'
                f'{code_rows(P, probs, thr)}'
                f'<div class="legend"><span><i style="background:linear-gradient(90deg,#6366f1,#2dd4bf)"></i>suggested</span>'
                f'<span><i style="background:#33405f"></i>not suggested</span>'
                f'<span><i style="background:#f59e0b;width:3px"></i>threshold {thr:.2f}</span></div></div>',
                unsafe_allow_html=True)
            if res["n_total"] > P.S * P.C:
                st.caption(f"The note has {res['n_total']} tokens; only the first {P.S * P.C} were read.")
            st.caption("Probabilities are raw model outputs (not calibrated). The model tends to be slightly overconfident.")

    if res:
        rl = res["lang"]
        P = get_predictor(rl); probs = res["probs"]; order = np.argsort(-probs)
        choices = [P.codes[i] for i in order if probs[i] >= thr] or [P.codes[order[0]]]
        sub = ("Choose a code to see the words the model attended to most for it, next to an English translation for reading."
               if rl == "es" else "Choose a code to see the words the model attended to most for it.")
        st.markdown(f'<div class="sechead"><h3>Evidence in the note</h3><div class="sub">{sub}</div></div>', unsafe_allow_html=True)
        code = st.selectbox("Code to explain", choices, label_visibility="collapsed")
        j = P.codes.index(code)
        orig = "Spanish original" if rl == "es" else "English note (PubMedBERT wordpieces)"
        if rl == "es":
            c1, c2 = st.columns(2, gap="medium")
        else:
            c1, c2 = st.container(), None
        with c1:
            st.markdown(f'<div class="textpane"><span class="tag">{orig} &middot; model input &middot; {html.escape(code)}</span>'
                        f'{highlight(res["text"], res["offs"], res["att"][:, j])}</div>', unsafe_allow_html=True)
        if c2 is not None:
          with c2:
            tr = st.session_state.get("translation")
            if tr is None and setting("TRANSLATE_LIVE", "1") != "0":
                if st.button("Translate to English"):
                    try:
                        with st.spinner("Translating..."):
                            st.session_state["translation"] = translate_es_en(res["text"])
                        st.rerun()
                    except Exception as e:
                        st.warning(f"Translation is unavailable right now ({type(e).__name__}).")
            elif tr is None:
                st.markdown('<div class="textpane"><span class="tag">English translation</span>Translation is switched off for this deployment.</div>',
                            unsafe_allow_html=True)
            if tr is not None:
                st.markdown(f'<div class="textpane"><span class="tag">English translation &middot; for reading only</span>{html.escape(tr)}</div>',
                            unsafe_allow_html=True)
        st.markdown('<div class="legend"><span>Attention</span><span class="gradient"></span><span>low to high</span></div>', unsafe_allow_html=True)
        if rl == "es":
            st.caption("Highlights show where the model looked, a hint about what it used and not proof of why it decided. Function words such as "
                       "\"de\" can be highlighted. Translations of the three examples were written by hand; other notes use an automatic "
                       "translation model. The classifier always reads the Spanish original, never the translation.")
        else:
            st.caption("English mode runs the paper's baseline: PubMedBERT trained on English translations of the CodiEsp notes, with the same PLM-ICD head. "
                       "It is the weaker model in our comparison. Highlights are a hint about where it looked, not proof of why it decided.")

with tab_how:
    st.markdown("""
<div class="card"><h3>From note to codes in five steps</h3><div class="sub">The same pipeline as in the paper.</div>
<div class="steps">
<div class="step"><div class="n">1</div><b>Split</b><span>The note becomes blocks of 128 tokens, up to 10 blocks (1,280 tokens).</span></div>
<div class="step"><div class="n">2</div><b>Encode</b><span>A clinical Spanish RoBERTa turns every token into 768 numbers.</span></div>
<div class="step"><div class="n">3</div><b>Attend</b><span>Each of the 50 codes has its own attention over the words of the note.</span></div>
<div class="step"><div class="n">4</div><b>Score</b><span>A classifier turns each code's summary into one probability.</span></div>
<div class="step"><div class="n">5</div><b>Decide</b><span>Codes at or above the threshold (0.5 in the paper) are suggested.</span></div>
</div></div>
<div class="card"><h3>Why label-wise attention?</h3><div class="sub">Different codes depend on different parts of a note. One attention per code lets the model focus on the sentence about lymph nodes for a lymph-node code, and on the mention of fever for a fever code. It also gives the highlights you see on the first tab.</div></div>
<div class="card"><h3>Why two models?</h3><div class="sub">The language switch picks the encoder. Spanish notes go to a clinical Spanish RoBERTa. English notes go to PubMedBERT, the English baseline from the paper. In our controlled comparison the Spanish model on Spanish text beat PubMedBERT on English translations of the same notes, so the English option is there for comparison and for English readers. Both were trained only on CodiEsp, which is Spanish text or its translation.</div></div>
""", unsafe_allow_html=True)

with tab_evi:
    st.markdown("""
<div class="card"><h3>Results on CodiEsp (50 codes)</h3><div class="sub">Micro-F1 and macro-F1 at threshold 0.5. Same folds and recipe family for every row.</div>
<table class="res"><tr><th>Evaluation</th><th>Model</th><th style="text-align:right">Micro-F1</th><th style="text-align:right">Macro-F1</th></tr>
<tr class="best"><td>5-fold cross-validation, 649 notes (3-seed average)</td><td>Clinical Spanish RoBERTa, Spanish text</td><td class="num">0.880</td><td class="num">0.864</td></tr>
<tr><td>5-fold cross-validation, 649 notes (3-seed average)</td><td>PubMedBERT baseline, English translation</td><td class="num">0.740</td><td class="num">0.679</td></tr>
<tr class="best"><td>Official test set (one seed)</td><td>Clinical Spanish RoBERTa, Spanish text</td><td class="num">0.882</td><td class="num">0.864</td></tr>
<tr><td>Official test set (one seed)</td><td>PubMedBERT baseline, English translation</td><td class="num">0.787</td><td class="num">0.724</td></tr>
</table></div>
<div class="card"><h3>Limits you should know</h3><div class="sub">
The model only knows <b>50 codes</b>, which cover about 29% of all code assignments in CodiEsp (86.5% of notes contain at least one).
It was trained on 649 CodiEsp case reports and was not tested on other datasets, languages or real hospital notes.
Probabilities are not calibrated. It is a research prototype and no replacement for a human coder.</div></div>
<div class="card"><h3>Paper and code</h3><div class="sub">
<a href="https://github.com/jahnavi2306/medical-coding-bias-fix-" target="_blank" style="color:#2dd4bf">github.com/jahnavi2306/medical-coding-bias-fix-</a><br>
A Spanish Clinical Encoder Outperforms Translated-English Baselines for Automated ICD-10 Coding: A PLM-ICD Study on CodiEsp.</div></div>
""", unsafe_allow_html=True)
