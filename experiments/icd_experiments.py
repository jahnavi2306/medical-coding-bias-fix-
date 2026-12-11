#!/usr/bin/env python
"""
ICD-10 coding on CodiEsp: PLM-ICD baseline vs. upgrades, one resumable script (Kaggle or Colab).

Protocol (identical for every configuration, so differences are attributable):
  * Pool = CodiEsp train + dev notes that carry >=1 of the 50 most frequent train codes (about 649 notes).
  * K-fold cross-validation (default 5). Every note is predicted exactly once by a model that never saw it
    ("out-of-fold", OOF). Inside each fold, 10% of the training notes pick the checkpoint (best macro-F1).
  * Fold split depends only on the run seed, so all configurations share the SAME folds. That makes
    ensembling their OOF predictions valid and lets us do paired bootstrap tests.

Stages:
  python icd_experiments.py prep                                   # download CodiEsp, tokenise, cache
  python icd_experiments.py train  --configs base_en --seeds 42    # resumable: finished folds are skipped
  python icd_experiments.py report                                 # metrics, ensembles, calibration, CIs, figures
Add --tiny to smoke-test everything on CPU with a random 2-layer model and synthetic data (no downloads).
"""
import argparse, glob, hashlib, json, math, os, pickle, random, sys, time, urllib.request, zipfile
import numpy as np

# ----------------------------------------------------------------------------------------------- settings
ZENODO_URL = "https://zenodo.org/records/3693570/files/codiesp.zip?download=1"
CHUNK, MAX_CHUNKS, N_CODES = 128, 10, 50
ENC = {"en": "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext",
       "es": "PlanTL-GOB-ES/roberta-base-biomedical-clinical-es",
       # control: general-domain Spanish BERT (no clinical pretraining), same Spanish text as "es"
       "es_beto": "dccuchile/bert-base-spanish-wwm-cased",
       # language-independence test: ONE multilingual encoder, run on the English and on the Spanish version of every note
       "xlmr_en": "FacebookAI/xlm-roberta-base", "xlmr_es": "FacebookAI/xlm-roberta-base"}
TEXT_DIR = {"en": "text_files_en", "es": "text_files", "es_beto": "text_files", "xlmr_en": "text_files_en", "xlmr_es": "text_files"}

# base_en reproduces the earlier baseline recipe (constant LR, 8 epochs). The others change ONE thing at a time.
CONFIGS = {
    "base_en":  dict(lang="en", epochs=8,  sched="const",  warmup=0.0,  clip=None, lr_enc=2e-5, lr_head=1e-3),
    "sched_en": dict(lang="en", epochs=8,  sched="linear", warmup=0.06, clip=1.0,  lr_enc=2e-5, lr_head=1e-3),
    "long_en":  dict(lang="en", epochs=15, sched="linear", warmup=0.06, clip=1.0,  lr_enc=2e-5, lr_head=1e-3),
    "long_es":  dict(lang="es", epochs=15, sched="linear", warmup=0.06, clip=1.0,  lr_enc=2e-5, lr_head=1e-3),
    # rare-code re-weighting: positive examples of code j get weight min((neg/pos)^alpha, cap), computed on the FIT notes only
    "long_es_pw": dict(lang="es", epochs=15, sched="linear", warmup=0.06, clip=1.0, lr_enc=2e-5, lr_head=1e-3, pos_alpha=0.5, pos_cap=10.0),
    "long_xlmr_en": dict(lang="xlmr_en", epochs=15, sched="linear", warmup=0.06, clip=1.0, lr_enc=2e-5, lr_head=1e-3),
    "long_xlmr_es": dict(lang="xlmr_es", epochs=15, sched="linear", warmup=0.06, clip=1.0, lr_enc=2e-5, lr_head=1e-3),
    # XLM-R was still improving at epoch 15 (best epochs 11-15): same recipe, 25 epochs, to test whether the language effect survives full training
    "x25_xlmr_en": dict(lang="xlmr_en", epochs=25, sched="linear", warmup=0.06, clip=1.0, lr_enc=2e-5, lr_head=1e-3),
    "x25_xlmr_es": dict(lang="xlmr_es", epochs=25, sched="linear", warmup=0.06, clip=1.0, lr_enc=2e-5, lr_head=1e-3),
    "long_beto": dict(lang="es_beto", epochs=15, sched="linear", warmup=0.06, clip=1.0, lr_enc=2e-5, lr_head=1e-3),
    # CAML (Mullenbach et al., 2018): word-piece embeddings -> 1-D convolution -> label-wise attention, trained from scratch.
    # Same tokens, same folds, same label set; only the encoder differs from PLM-ICD (here: no pretraining).
    "caml_en": dict(lang="en", arch="caml", epochs=40, sched="linear", warmup=0.06, clip=1.0, lr_enc=1e-3, lr_head=1e-3),
    "caml_es": dict(lang="es", arch="caml", epochs=40, sched="linear", warmup=0.06, clip=1.0, lr_enc=1e-3, lr_head=1e-3),
    # longer/higher-LR CAML: the first CAML run was still improving at epoch 40 (CAML was designed for ~50x more notes and far more training steps)
    "caml2_en": dict(lang="en", arch="caml", epochs=100, sched="linear", warmup=0.06, clip=1.0, lr_enc=2e-3, lr_head=2e-3),
    "caml2_es": dict(lang="es", arch="caml", epochs=100, sched="linear", warmup=0.06, clip=1.0, lr_enc=2e-3, lr_head=2e-3),
    # classical baseline, produced by tfidf_baseline.py (not trained by this script); listed so `report` includes it
    "tfidf_en": dict(kind="tfidf_lr"),
    "tfidf_es": dict(kind="tfidf_lr"),
}
# Ensembles are averages of OOF probabilities of the listed configs (all trained on identical folds).
ENSEMBLES = {
    "ens_en(base+long)":      ["base_en", "long_en"],
    "hybrid(long_en+long_es)": ["long_en", "long_es"],
    "hybrid_all":             ["base_en", "long_en", "long_es"],
    "es_pair(clin+general)":  ["long_es", "long_beto"],
    "es+es_pw":               ["long_es", "long_es_pw"],
}
BASELINE = "base_en"

OUT = "/kaggle/working/icd_out" if os.path.isdir("/kaggle/working") else os.path.abspath("icd_out")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------------------------- data
def find_root():
    hits = glob.glob("/kaggle/input/**/train/trainD.tsv", recursive=True) + \
           glob.glob("/content/**/train/trainD.tsv", recursive=True) + \
           glob.glob(os.path.join(OUT, "raw", "**", "train", "trainD.tsv"), recursive=True) + \
           glob.glob(os.path.join(os.path.dirname(OUT), "icd_out", "raw", "**", "train", "trainD.tsv"), recursive=True)   # reuse the raw data of the main run
    return os.path.dirname(os.path.dirname(hits[0])) if hits else None


def ensure_raw():
    root = find_root()
    if root:
        return root
    raw = os.path.join(OUT, "raw"); os.makedirs(raw, exist_ok=True)
    zpath = os.path.join(raw, "codiesp.zip")
    log("CodiEsp not found locally; downloading from Zenodo (needs Internet ON) ...")
    urllib.request.urlretrieve(ZENODO_URL, zpath)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(raw)
    for inner in glob.glob(os.path.join(raw, "**", "*.zip"), recursive=True):   # in case of nested zips
        if inner != zpath:
            with zipfile.ZipFile(inner) as z:
                z.extractall(os.path.dirname(inner))
    root = find_root()
    if not root:
        sys.exit("Could not find train/trainD.tsv after extraction. Upload the CodiEsp folder as a Kaggle dataset.")
    return root


def read_labels(root, split):
    rows = [l.rstrip("\n").split("\t")[:2] for l in open(os.path.join(root, split, f"{split}D.tsv"), encoding="utf-8") if l.strip()]
    return [(d, c.lower()) for d, c in rows if not (d.lower() in ("articleid", "doc_id") or c.lower() == "code")]


def build_notes(root):
    """Returns doc_ids, label matrix, top-50 codes. Top-50 are chosen from TRAIN counts only (as before)."""
    tr, dv = read_labels(root, "train"), read_labels(root, "dev")
    from collections import Counter
    top = sorted(c for c, _ in Counter(c for _, c in tr).most_common(N_CODES))
    idx = {c: i for i, c in enumerate(top)}
    docs, labs, src = [], {}, []
    for split, rows in (("train", tr), ("dev", dv)):
        per = {}
        for d, c in rows:
            if c in idx:
                per.setdefault(d, set()).add(c)
        for d in sorted(per):
            docs.append((split, d)); labs[(split, d)] = per[d]
    Y = np.zeros((len(docs), N_CODES), dtype=np.float32)
    for i, k in enumerate(docs):
        for c in labs[k]:
            Y[i, idx[c]] = 1
    return docs, Y, top


def tiny_data(n=80, seed=0):
    r = np.random.RandomState(seed)
    Y = (r.rand(n, N_CODES) < 0.06).astype(np.float32)
    Y[np.arange(n), r.randint(0, N_CODES, n)] = 1
    top = [f"c{i:02d}" for i in range(N_CODES)]
    X = {}
    for lang, pad in (("en", 0), ("es", 1), ("es_beto", 1), ("xlmr_en", 1), ("xlmr_es", 1)):
        x = np.full((n, 3, CHUNK), pad, dtype=np.int64)
        for i in range(n):
            L = r.randint(60, 3 * CHUNK)
            toks = r.randint(5, 900, L)
            for c in np.where(Y[i] > 0)[0]:                 # plant a weak signal so the model can learn something
                toks[r.randint(0, L)] = 900 + c % 90
            x[i].reshape(-1)[:L] = toks
        X[lang] = x
    return X, Y, top


def prep(tiny=False):
    os.makedirs(os.path.join(OUT, "cache"), exist_ok=True)
    cache = os.path.join(OUT, "cache", "tiny.pkl" if tiny else "data.pkl")
    old = pickle.load(open(cache, "rb")) if os.path.exists(cache) else None
    if old is not None and all(l in old["X"] for l in ENC):
        log("cache exists:", cache); return
    if tiny:
        X, Y, top = tiny_data(); docs = [("tiny", str(i)) for i in range(len(Y))]
        pickle.dump(dict(X=X, Y=Y, top=top, docs=docs, pad={"en": 0, "es": 1, "es_beto": 1, "xlmr_en": 1, "xlmr_es": 1}), open(cache, "wb")); return
    from transformers import AutoTokenizer
    root = ensure_raw(); log("data root:", root)
    docs, Y, top = build_notes(root)
    if old is not None:                                  # keep earlier tokenisations untouched; only add missing encoders
        assert old["docs"] == docs and np.array_equal(old["Y"], Y), "cache does not match the data; delete it"
    log(f"{len(docs)} notes ({sum(d[0]=='train' for d in docs)} train + {sum(d[0]=='dev' for d in docs)} dev); "
        f"{Y.sum()/len(Y):.2f} codes/note; every code has >= {int(Y.sum(0).min())} positive notes")
    X, pad = (dict(old["X"]), dict(old["pad"])) if old is not None else ({}, {})
    for lang in ENC:
        if lang in X:
            continue
        tok = AutoTokenizer.from_pretrained(ENC[lang]); pad[lang] = tok.pad_token_id
        arr = np.full((len(docs), MAX_CHUNKS, CHUNK), tok.pad_token_id, dtype=np.int64); lens = []
        for i, (split, d) in enumerate(docs):
            text = open(os.path.join(root, split, TEXT_DIR[lang], d + ".txt"), encoding="utf-8").read()
            ids = tok.encode(text, add_special_tokens=False); lens.append(len(ids))
            ids = ids[: MAX_CHUNKS * CHUNK]
            arr[i].reshape(-1)[: len(ids)] = ids
        lens = np.array(lens)
        log(f"[{lang}] tokens/note mean={lens.mean():.0f} median={np.median(lens):.0f} max={lens.max()}; "
            f"truncated (> {MAX_CHUNKS*CHUNK}): {(lens > MAX_CHUNKS*CHUNK).sum()} notes; pad id={tok.pad_token_id}")
        X[lang] = arr
    pickle.dump(dict(X=X, Y=Y, top=top, docs=docs, pad=pad), open(cache, "wb"))
    log("saved", cache)


def load(tiny=False):
    return pickle.load(open(os.path.join(OUT, "cache", "tiny.pkl" if tiny else "data.pkl"), "rb"))


# ----------------------------------------------------------------------------------------------- model / training
def make_caml(lang, n_labels, pad_id, tiny):
    """CAML-style baseline: embedding(100) -> Conv1d(kernel 10, 50 filters) -> tanh -> label-wise attention (as in CAML, top-50 setting)."""
    import torch, torch.nn as nn
    from transformers import AutoConfig
    vocab = 1000 if tiny else AutoConfig.from_pretrained(ENC[lang]).vocab_size

    class Enc(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(vocab, 100, padding_idx=pad_id)
            self.drop = nn.Dropout(0.2)
            self.conv = nn.Conv1d(100, 50, kernel_size=10, padding=5)
            nn.init.xavier_uniform_(self.conv.weight)

        def forward(self, flat):                              # flat: (B, T) token ids
            e = self.drop(self.emb(flat)).transpose(1, 2)
            return torch.tanh(self.conv(e))[:, :, : flat.shape[1]].transpose(1, 2)   # (B, T, 50)

    class CAML(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = Enc()
            self.attention = nn.Linear(50, n_labels, bias=False)
            self.classifier = nn.Linear(50, n_labels)
            nn.init.xavier_uniform_(self.attention.weight); nn.init.xavier_uniform_(self.classifier.weight)
            self.pad = pad_id

        def forward(self, ids):
            B = ids.shape[0]; flat = ids.reshape(B, -1)
            h = self.encoder(flat)
            sc = self.attention(h).masked_fill((flat == self.pad).unsqueeze(-1), -1e4)
            w = torch.softmax(sc.float(), dim=1).to(h.dtype)
            rep = torch.einsum("btl,bth->blh", w, h)
            return (self.classifier.weight.mul(rep).sum(2) + self.classifier.bias).float()
    return CAML()


def make_model(lang, n_labels, pad_id, tiny, arch="plm"):
    import torch, torch.nn as nn
    from transformers import AutoModel, BertConfig, BertModel
    if arch == "caml":
        return make_caml(lang, n_labels, pad_id, tiny)

    class PLM_ICD(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = BertModel(BertConfig(vocab_size=1000, hidden_size=32, num_hidden_layers=2,
                                                num_attention_heads=2, intermediate_size=64, max_position_embeddings=CHUNK + 4)) \
                if tiny else AutoModel.from_pretrained(ENC[lang])
            h = self.encoder.config.hidden_size
            self.attention = nn.Linear(h, n_labels, bias=False)    # label-wise attention queries
            self.classifier = nn.Linear(h, n_labels)
            self.pad = pad_id

        def forward(self, ids):
            B, C, S = ids.shape
            flat = ids.reshape(-1, S)
            h = self.encoder(input_ids=flat, attention_mask=(flat != self.pad).long()).last_hidden_state
            h = h.reshape(B, C * S, -1)
            sc = self.attention(h).masked_fill((ids.reshape(B, -1) == self.pad).unsqueeze(-1), -1e4)
            w = torch.softmax(sc.float(), dim=1).to(h.dtype)
            rep = torch.einsum("btl,bth->blh", w, h)
            return (self.classifier.weight.mul(rep).sum(2) + self.classifier.bias).float()
    return PLM_ICD()


def macro_f1(y, p, thr=0.5):
    from sklearn.metrics import f1_score
    return f1_score(y, (p > thr).astype(int), average="macro", zero_division=0)


def train_fold(cfg, seed, X, Y, fit, va, ho, pad_id, tiny):
    import torch, torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = dev.type == "cuda"
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    epochs = 2 if tiny else cfg["epochs"]
    model = make_model(cfg["lang"], Y.shape[1], pad_id, tiny, cfg.get("arch", "plm")).to(dev)
    opt = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": cfg["lr_enc"]},
        {"params": list(model.attention.parameters()) + list(model.classifier.parameters()), "lr": cfg["lr_head"]}])
    bs = 4
    steps = epochs * math.ceil(len(fit) / bs); warm = int(cfg["warmup"] * steps)
    if cfg["sched"] == "linear":
        lam = lambda s: (s + 1) / max(warm, 1) if s < warm else max(0.0, (steps - s) / max(steps - warm, 1))
    else:
        lam = lambda s: 1.0
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lam)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    Xt, Yt = torch.tensor(X), torch.tensor(Y)
    pw = None
    if cfg.get("pos_alpha"):                       # weights come from the FIT notes only, never from held-out notes
        pos = Y[fit].sum(0); neg = len(fit) - pos
        pw = torch.tensor(np.minimum((neg / np.maximum(pos, 1)) ** cfg["pos_alpha"], cfg.get("pos_cap", 10.0)), dtype=torch.float32).to(dev)
    loader = DataLoader(TensorDataset(Xt[fit], Yt[fit]), batch_size=bs, shuffle=True, generator=torch.Generator().manual_seed(seed))

    @torch.no_grad()
    def predict(idx):
        model.eval(); out = []
        for i in range(0, len(idx), 8):
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                out.append(torch.sigmoid(model(Xt[idx[i:i + 8]].to(dev))).float().cpu())
        return torch.cat(out).numpy()

    best, best_ep, state, hist = -1.0, 0, None, []
    for ep in range(1, epochs + 1):
        model.train(); run = 0.0
        for x, y in loader:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(x)
            loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pw)
            scaler.scale(loss).backward()
            if cfg["clip"]:
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
            scaler.step(opt); scaler.update(); sched.step()
            run += loss.item() * len(x)
        vp = predict(va); f1 = macro_f1(Y[va], vp)
        hist.append(dict(epoch=ep, train_loss=run / len(fit), val_macro_f1=f1))
        log(f"    ep{ep:>2} loss={run/len(fit):.4f} val_macroF1={f1:.3f}")
        if f1 > best:
            best, best_ep = f1, ep
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    p = predict(ho)
    del model, opt, state
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return dict(probs=p, best_epoch=best_ep, history=hist)


def folds_for(n, seed, k):
    from sklearn.model_selection import KFold
    return list(KFold(k, shuffle=True, random_state=seed).split(np.arange(n)))


def fold_path(name, seed, k):
    return os.path.join(OUT, "folds", f"{name}_seed{seed}_fold{k}.pkl")


def cfg_tag(cfg, k, tiny):
    return hashlib.md5(json.dumps([cfg, k, tiny, MAX_CHUNKS, CHUNK], sort_keys=True).encode()).hexdigest()[:10]


def train(names, seeds, k, tiny, max_hours, fold_seed=None):
    os.makedirs(os.path.join(OUT, "folds"), exist_ok=True)
    D = load(tiny); n = len(D["Y"]); t0 = time.time()
    for seed in seeds:
        fs = seed if fold_seed is None else fold_seed       # fold_seed fixes the partition; seed then changes only the initialisation
        splits = folds_for(n, fs, k)
        for name in names:
            cfg = CONFIGS[name]; tag = cfg_tag(cfg, k, tiny)
            for f, (tr, ho) in enumerate(splits):
                path = fold_path(name, seed, f)
                if os.path.exists(path):
                    r = pickle.load(open(path, "rb"))
                    if r["tag"] != tag or r.get("fold_seed", seed) != fs:
                        sys.exit(f"{path} was made with different settings or folds; delete it or use another seed label.")
                    continue
                if max_hours and (time.time() - t0) / 3600 > max_hours:
                    log(f"time budget of {max_hours} h reached - stopping cleanly. Save the notebook version, then re-run to resume.")
                    return
                perm = np.random.RandomState(fs + f).permutation(tr)
                nv = max(int(len(perm) * 0.10), 2); va, fit = perm[:nv], perm[nv:]
                log(f"[{name}] seed {seed} fold {f}: fit={len(fit)} inner-val={len(va)} held-out={len(ho)}")
                t1 = time.time()
                r = train_fold(cfg, seed + f, D["X"][cfg["lang"]], D["Y"], fit, va, ho, D["pad"][cfg["lang"]], tiny)
                r.update(ho=ho, tag=tag, fold_seed=fs)
                pickle.dump(r, open(path, "wb"))
                log(f"[{name}] seed {seed} fold {f} done in {(time.time()-t1)/60:.1f} min, best epoch {r['best_epoch']}")
    log("train stage finished")


def load_oof(name, seed, k, n, n_labels):
    oof = np.zeros((n, n_labels), dtype=np.float32); eps = []
    for f in range(k):
        p = fold_path(name, seed, f)
        if not os.path.exists(p):
            return None, None
        r = pickle.load(open(p, "rb")); oof[r["ho"]] = r["probs"]; eps.append(r["best_epoch"])
    return oof, eps


# ----------------------------------------------------------------------------------------------- metrics
EPS = 1e-6
logit = lambda p: np.log(np.clip(p, EPS, 1 - EPS) / (1 - np.clip(p, EPS, 1 - EPS)))
sigm = lambda z: 1 / (1 + np.exp(-z))


def ece(y, p, nb=10):
    y, p = y.ravel(), p.ravel(); b = np.minimum((p * nb).astype(int), nb - 1); t = 0.0
    for i in range(nb):
        m = b == i
        if m.any():
            t += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(t)


def cross_fit_ts(y, p, k=5, seed=0):
    from scipy.optimize import minimize_scalar
    from sklearn.model_selection import KFold
    z = logit(p); out = np.zeros_like(p, dtype=float); temps = []
    for tr, ho in KFold(k, shuffle=True, random_state=seed).split(np.arange(len(y))):
        def nll(T):
            q = np.clip(sigm(z[tr] / T), EPS, 1 - EPS)
            return -np.mean(y[tr] * np.log(q) + (1 - y[tr]) * np.log(1 - q))
        T = minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x
        out[ho] = sigm(z[ho] / T); temps.append(T)
    return out, temps


def counts(y, p, thr=0.5):
    pred, yb = p > thr, y > 0.5
    return (pred & yb).astype(float), (pred & ~yb).astype(float), (~pred & yb).astype(float)


def f1_from(tp, fp, fn, w):
    TP, FP, FN = w @ tp, w @ fp, w @ fn
    micro = 2 * TP.sum() / max(2 * TP.sum() + FP.sum() + FN.sum(), 1e-9)
    d = 2 * TP + FP + FN
    macro = np.mean(np.where(d > 0, 2 * TP / np.maximum(d, 1e-9), 0.0))
    return micro, macro


def boot_diff(y, pa, pb, nb=2000, seed=0):
    """Paired bootstrap over notes of (B - A) for micro-F1 and macro-F1 at 0.5."""
    A, B = counts(y, pa), counts(y, pb); n = len(y); r = np.random.default_rng(seed); d = []
    for _ in range(nb):
        w = np.bincount(r.integers(0, n, n), minlength=n).astype(float)
        a, b = f1_from(*A, w), f1_from(*B, w); d.append((b[0] - a[0], b[1] - a[1]))
    d = np.array(d); one = np.ones(n)
    a0, b0 = f1_from(*A, one), f1_from(*B, one); out = {}
    for i, m in enumerate(("micro", "macro")):
        lo, hi = np.percentile(d[:, i], [2.5, 97.5])
        out[m] = (b0[i] - a0[i], lo, hi, bool(lo > 0 or hi < 0))
    return out


def tuned_f1(Y, p, k=5, seed=0, grid=np.arange(0.05, 0.96, 0.05)):
    """F1 with ONE global threshold per model, chosen on the other folds only (cross-fitted), so no model is judged at a bad fixed 0.5."""
    from sklearn.model_selection import KFold
    pred = np.zeros(p.shape, bool); ts = []
    for tr, ho in KFold(k, shuffle=True, random_state=seed).split(np.arange(len(Y))):
        best = max(grid, key=lambda t: f1_from(*counts(Y[tr], p[tr], t), np.ones(len(tr)))[0])
        pred[ho] = p[ho] > best; ts.append(float(best))
    yb = Y > .5
    mi, ma = f1_from((pred & yb).astype(float), (pred & ~yb).astype(float), (~pred & yb).astype(float), np.ones(len(Y)))
    return mi, ma, float(np.mean(ts))


def report(k, tiny, only_seeds=None):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import average_precision_score
    D = load(tiny); Y = D["Y"]; n, L = Y.shape
    seeds = sorted({int(os.path.basename(p).split("_seed")[1].split("_")[0]) for p in glob.glob(os.path.join(OUT, "folds", "*.pkl"))})
    if only_seeds:
        seeds = [s for s in seeds if s in only_seeds]
    REP = "report" if not only_seeds else "report_seeds_" + "_".join(map(str, only_seeds))
    single = {}                                                    # (config, seed) -> oof
    for name in CONFIGS:
        for s in seeds:
            o, eps = load_oof(name, s, k, n, L)
            if o is not None:
                single[(name, s)] = (o, eps)
    if not single:
        sys.exit("No finished configurations yet. Run the train stage first.")
    avg = {}                                                       # config -> mean over seeds
    for name in CONFIGS:
        ps = [single[(name, s)][0] for s in seeds if (name, s) in single]
        if ps:
            avg[name] = np.mean(ps, axis=0)
    rows = {}                                                      # label -> probability matrix
    for (name, s), (o, _) in sorted(single.items()):
        rows[f"{name} [seed {s}]"] = o
    for name, p in avg.items():
        nseed = sum((name, s) in single for s in seeds)
        if nseed > 1:
            rows[f"{name} [{nseed}-seed avg]"] = p
    for ename, members in ENSEMBLES.items():
        if all(m in avg for m in members):
            rows[f"{ename}"] = np.mean([avg[m] for m in members], axis=0)

    def metrics(p):
        mi, ma = f1_from(*counts(Y, p), np.ones(n))
        ap_mi = average_precision_score(Y.ravel(), p.ravel())
        ap_ma = np.mean([average_precision_score(Y[:, j], p[:, j]) for j in range(L) if Y[:, j].sum() > 0])
        ts, _ = cross_fit_ts(Y, p)
        return dict(micro_F1=mi, macro_F1=ma, micro_AP=ap_mi, macro_AP=ap_ma,
                    ECE=ece(Y, p), ECE_TS=ece(Y, ts), Brier=float(np.mean((p - Y) ** 2)), Brier_TS=float(np.mean((ts - Y) ** 2)))
    table = {k_: metrics(p) for k_, p in rows.items()}
    cols = ["micro_F1", "macro_F1", "micro_AP", "macro_AP", "ECE", "ECE_TS", "Brier", "Brier_TS"]
    lines = [f"Notes: {n}  |  codes: {L}  |  {k}-fold out-of-fold predictions, threshold 0.5\n",
             f"{'model':<34}" + "".join(f"{c:>10}" for c in cols)]
    for lab, m in table.items():
        lines.append(f"{lab:<34}" + "".join(f"{m[c]:10.4f}" for c in cols))
    lines += ["", "F1 with one global threshold per model, chosen on the other folds (fair to models whose probabilities are not centred on 0.5)",
              f"{'model':<34}{'threshold':>10}{'micro_F1':>10}{'macro_F1':>10}"]
    for lab, p in rows.items():
        mi_t, ma_t, th = tuned_f1(Y, p)
        table[lab].update(micro_F1_tuned=mi_t, macro_F1_tuned=ma_t, thr=th)
        lines.append(f"{lab:<34}{th:10.2f}{mi_t:10.4f}{ma_t:10.4f}")
    # paired bootstrap vs baseline, using the same seed's baseline where it exists
    lines += ["", "Paired bootstrap vs baseline (diff = model - baseline; * = 95% interval excludes 0)"]
    lines.append(f"{'model':<34}{'dMicroF1':>10}{'95% CI':>20}{'dMacroF1':>10}{'95% CI':>20}")
    for lab, p in rows.items():
        base_lab = None
        if "[seed " in lab:
            s = lab.split("[seed ")[1].rstrip("]"); base_lab = f"{BASELINE} [seed {s}]"
        elif lab.endswith("-seed avg]") and f"{BASELINE} [{lab.split('[')[1]}" in rows:
            base_lab = f"{BASELINE} [{lab.split('[')[1]}"
        else:
            nseeds = len(seeds); cand = [x for x in rows if x.startswith(BASELINE + " [")]
            base_lab = next((x for x in cand if x.endswith("avg]")), cand[0] if cand else None)
        if base_lab is None or base_lab == lab or base_lab not in rows:
            continue
        r = boot_diff(Y, rows[base_lab], p)
        fm = lambda t: f"{t[0]:+.4f}{'*' if t[3] else ' '}"
        lines.append(f"{lab:<34}{fm(r['micro']):>10}{'['+format(r['micro'][1],'+.3f')+','+format(r['micro'][2],'+.3f')+']':>20}"
                     f"{fm(r['macro']):>10}{'['+format(r['macro'][1],'+.3f')+','+format(r['macro'][2],'+.3f')+']':>20}   (vs {base_lab})")
    # seed noise: spread of the same config across seeds
    lines += ["", "Seed-to-seed spread (same config, different fold partitions / init):"]
    for name in CONFIGS:
        v = [table[f"{name} [seed {s}]"] for s in seeds if f"{name} [seed {s}]" in table]
        if len(v) > 1:
            lines.append(f"  {name}: micro-F1 " + ", ".join(f"{m['micro_F1']:.3f}" for m in v) +
                         " | macro-F1 " + ", ".join(f"{m['macro_F1']:.3f}" for m in v))
    lines += ["", "Best epoch per fold: " + "; ".join(f"{nm}[{s}]={single[(nm, s)][1]}" for (nm, s) in sorted(single))]
    text = "\n".join(lines); print(text)
    os.makedirs(os.path.join(OUT, REP), exist_ok=True)
    open(os.path.join(OUT, REP, "results.txt"), "w").write(text)
    json.dump(table, open(os.path.join(OUT, REP, "results.json"), "w"), indent=1)

    # per-code F1 for best vs baseline
    top = D["top"]; base = next((p for lab, p in rows.items() if lab.startswith(BASELINE)), None)
    best_lab = max(table, key=lambda x: table[x]["macro_F1"]); bestp = rows[best_lab]
    if base is not None:
        from sklearn.metrics import f1_score
        fb = f1_score(Y, (base > .5).astype(int), average=None, zero_division=0)
        fx = f1_score(Y, (bestp > .5).astype(int), average=None, zero_division=0)
        with open(os.path.join(OUT, REP, "per_code_f1.csv"), "w") as fh:
            fh.write(f"code,support,F1_baseline,F1_{best_lab.replace(',', ' ')}\n")
            for j in range(L):
                fh.write(f"{top[j]},{int(Y[:, j].sum())},{fb[j]:.4f},{fx[j]:.4f}\n")
    # figures
    labs = list(table)
    fig, ax = plt.subplots(figsize=(9, 0.38 * len(labs) + 1.5))
    yy = np.arange(len(labs)); ax.barh(yy - 0.2, [table[l]["micro_F1"] for l in labs], 0.4, label="micro-F1")
    ax.barh(yy + 0.2, [table[l]["macro_F1"] for l in labs], 0.4, label="macro-F1")
    ax.set_yticks(yy); ax.set_yticklabels(labs, fontsize=8); ax.invert_yaxis(); ax.legend(); ax.set_xlabel("F1 (out-of-fold, 0.5 threshold)")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, REP, "fig_f1.png"), dpi=200); plt.close()
    fig, ax = plt.subplots(figsize=(4.8, 4.4)); ax.plot([0, 1], [0, 1], "k--", lw=1)
    for lab in {BASELINE + " [seed " + str(seeds[0]) + "]", best_lab} & set(rows):
        p, yv = rows[lab].ravel(), Y.ravel(); b = np.minimum((p * 10).astype(int), 9)
        ok = [i for i in range(10) if (b == i).any()]
        ax.plot([p[b == i].mean() for i in ok], [yv[b == i].mean() for i in ok], "o-", ms=4, label=lab)
    ax.set_xlabel("mean predicted probability"); ax.set_ylabel("observed fraction positive"); ax.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, REP, "fig_reliability.png"), dpi=200); plt.close()
    log("report written to", os.path.join(OUT, REP))


# ----------------------------------------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prep", "train", "report"])
    ap.add_argument("--configs", default="base_en,sched_en,long_en,long_es")
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--max_hours", type=float, default=0, help="stop starting new folds after this many hours (0 = no limit)")
    ap.add_argument("--fold_seed", type=int, default=None, help="fix the fold partition; --seeds then changes only the initialisation")
    ap.add_argument("--report_seeds", default="", help="report only these seed labels, e.g. 7,8 (written to its own report_seeds_* folder)")
    ap.add_argument("--n_codes", type=int, default=None, help="number of most frequent train codes to model (default 50); use a separate --out folder")
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.out:
        OUT = a.out
    if a.n_codes:
        if not a.out and not a.tiny:
            sys.exit("--n_codes needs its own --out folder, otherwise it would clash with the 50-code cache.")
        N_CODES = a.n_codes
    if a.tiny and not a.out:
        OUT = os.path.join(OUT, "tiny")
    os.makedirs(OUT, exist_ok=True)
    if a.stage == "prep":
        prep(a.tiny)
    elif a.stage == "train":
        prep(a.tiny)
        train([c for c in a.configs.split(",") if c], [int(s) for s in a.seeds.split(",")], a.k, a.tiny, a.max_hours, a.fold_seed)
    else:
        report(a.k, a.tiny, [int(x) for x in a.report_seeds.split(",") if x] or None)
