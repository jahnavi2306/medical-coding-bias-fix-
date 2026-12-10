"""Official CodiEsp test-set check.

Trains each chosen config on ALL 649 pool notes (10% of them pick the checkpoint, as in cross-validation)
and scores the official CodiEsp test notes, restricted to the same 50 codes.
Resumable: one pickle per (config, seed) in icd_out/test/.

  python official_test.py --configs long_es,base_en --seeds 42
  python official_test.py --tiny      # CPU smoke test with random data
"""
import argparse, glob, json, os, pickle, sys, time
import numpy as np
import icd_experiments as E

GOLD_RECORD = "https://zenodo.org/api/records/3837305"


def find_gold_labels(root):
    pats = [os.path.join(E.OUT, "gold", "**", "testD.tsv"), "/kaggle/input/**/testD.tsv"]
    if root:
        pats.append(os.path.join(root, "**", "testD.tsv"))
    for pat in pats:
        hits = glob.glob(pat, recursive=True)
        for h in hits:
            if sum(1 for _ in open(h, encoding="utf-8")) > 5:      # an empty/header-only file is not a gold file
                return h
    return None


def download_gold():
    import urllib.request, zipfile
    E.log("test labels not found; downloading the gold-standard release from Zenodo (needs Internet ON) ...")
    meta = json.load(urllib.request.urlopen(GOLD_RECORD))
    d = os.path.join(E.OUT, "gold"); os.makedirs(d, exist_ok=True)
    for f in meta["files"]:
        dest = os.path.join(d, f["key"])
        if not os.path.exists(dest):
            E.log("  downloading", f["key"], f.get("size"))
            urllib.request.urlretrieve(f["links"]["self"], dest)
        if dest.endswith(".zip"):
            with zipfile.ZipFile(dest) as z:
                z.extractall(d)
    for inner in glob.glob(os.path.join(d, "**", "*.zip"), recursive=True):
        try:
            with zipfile.ZipFile(inner) as z:
                z.extractall(os.path.dirname(inner))
        except zipfile.BadZipFile:
            pass


def test_text_dir(root, lang):
    """Test notes' text: prefer the user's copy (same release as the training notes), else the gold release."""
    cands = []
    if root:
        cands.append(os.path.join(root, "test", E.TEXT_DIR[lang]))
    cands += glob.glob(os.path.join(E.OUT, "gold", "**", "test", E.TEXT_DIR[lang]), recursive=True)
    cands += glob.glob("/kaggle/input/**/test/" + E.TEXT_DIR[lang], recursive=True)
    for c in cands:
        if os.path.isdir(c) and glob.glob(os.path.join(c, "*.txt")):
            return c
    return None


def read_test_labels(path, top):
    idx = {c: i for i, c in enumerate(top)}
    per, all_docs = {}, set()
    for l in open(path, encoding="utf-8"):
        parts = l.rstrip("\n").split("\t")
        if len(parts) < 2 or parts[0].lower() in ("articleid", "doc_id") or parts[1].lower() == "code":
            continue
        all_docs.add(parts[0]); c = parts[1].lower()
        if c in idx:
            per.setdefault(parts[0], set()).add(c)
    return per, sorted(all_docs)


def metrics(y, p, thr):
    from sklearn.metrics import average_precision_score
    pred = (p > thr); yb = y > .5; one = np.ones(len(y))
    mi, ma = E.f1_from((pred & yb).astype(float), (pred & ~yb).astype(float), (~pred & yb).astype(float), one)
    has = y.sum(0) > 0
    return dict(micro_F1=mi, macro_F1=ma,
                micro_AP=float(average_precision_score(y, p, average="micro")),
                macro_AP=float(average_precision_score(y[:, has], p[:, has], average="macro")),
                ECE=E.ece(y, p), Brier=float(np.mean((p - y) ** 2)))


def cv_threshold(name, seed, k, n, nl, Y):
    oof, _ = E.load_oof(name, seed, k, n, nl)
    if oof is None:
        return 0.5
    grid = np.arange(0.05, 0.96, 0.05)
    return float(max(grid, key=lambda t: E.f1_from(*E.counts(Y, oof, t), np.ones(len(Y)))[0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="base_en,long_es"); ap.add_argument("--seeds", default="42")
    ap.add_argument("--k", type=int, default=5); ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--labels", default=None, help="path to the gold testD.tsv (optional)")
    a = ap.parse_args()
    if a.tiny:
        E.OUT = os.path.join(E.OUT, "tiny")
    names, seeds = a.configs.split(","), [int(s) for s in a.seeds.split(",")]
    D = E.load(a.tiny); n, nl = len(D["Y"]), D["Y"].shape[1]
    os.makedirs(os.path.join(E.OUT, "test"), exist_ok=True)

    # ---- test set ----
    if a.tiny:
        r = np.random.RandomState(1); nt = 30
        Yt = (r.rand(nt, nl) < 0.06).astype(np.float32); Yt[np.arange(nt), r.randint(0, nl, nt)] = 1
        Xt = {}
        for lang in set(E.CONFIGS[c]["lang"] for c in names):
            x = np.full((nt, D["X"][lang].shape[1], E.CHUNK), D["pad"][lang], dtype=np.int64)
            x[:, :2, :] = r.randint(5, 900, (nt, 2, E.CHUNK)); Xt[lang] = x
        test_ids = [f"t{i}" for i in range(nt)]
    else:
        root = E.find_root()
        lab = a.labels or find_gold_labels(root)
        if not lab:
            download_gold(); lab = find_gold_labels(root)
        if not lab:
            sys.exit("Could not find gold test labels (testD.tsv). Attach the Zenodo 3837305 release as a dataset and pass --labels.")
        E.log("test labels:", lab)
        per, all_docs = read_test_labels(lab, D["top"])
        test_ids = sorted(per)                                   # same rule as the pool: notes with >= 1 top-50 code
        E.log(f"test notes in gold file: {len(all_docs)}; with at least one of the 50 codes: {len(test_ids)}")
        idx = {c: i for i, c in enumerate(D["top"])}
        Yt = np.zeros((len(test_ids), nl), dtype=np.float32)
        for i, d in enumerate(test_ids):
            for c in per[d]:
                Yt[i, idx[c]] = 1
        from transformers import AutoTokenizer
        Xt = {}
        for lang in sorted(set(E.CONFIGS[c]["lang"] for c in names)):
            td = test_text_dir(root, lang)
            if td is None:
                sys.exit(f"No test text found for '{lang}' ({E.TEXT_DIR[lang]}). Configs using this language cannot be tested.")
            tok = AutoTokenizer.from_pretrained(E.ENC[lang])
            arr = np.full((len(test_ids), E.MAX_CHUNKS, E.CHUNK), tok.pad_token_id, dtype=np.int64)
            for i, d in enumerate(test_ids):
                ids = tok.encode(open(os.path.join(td, d + ".txt"), encoding="utf-8").read(), add_special_tokens=False)[: E.MAX_CHUNKS * E.CHUNK]
                arr[i].reshape(-1)[: len(ids)] = ids
            Xt[lang] = arr; E.log(f"[{lang}] test text from {td}")
    nt = len(test_ids)
    E.log(f"test set: {nt} notes, {Yt.sum()/nt:.2f} codes/note; every code present in test: {int((Yt.sum(0)>0).sum())}/{nl}")

    # ---- train on the whole pool, score the test notes ----
    for seed in seeds:
        for name in names:
            path = os.path.join(E.OUT, "test", f"{name}_seed{seed}.pkl")
            if os.path.exists(path):
                continue
            cfg = E.CONFIGS[name]; lang = cfg["lang"]
            perm = np.random.RandomState(seed).permutation(n); nv = max(int(n * 0.10), 2)
            va, fit = perm[:nv], perm[nv:]
            X = np.concatenate([D["X"][lang], Xt[lang]]); Y = np.concatenate([D["Y"], Yt])
            ho = np.arange(n, n + nt)
            E.log(f"[{name}] seed {seed}: fit={len(fit)} inner-val={len(va)} test={nt}")
            t1 = time.time()
            r = E.train_fold(cfg, seed, X, Y, fit, va, ho, D["pad"][lang], a.tiny)
            r.update(test_ids=test_ids, cfg=cfg)
            pickle.dump(r, open(path, "wb"))
            E.log(f"[{name}] seed {seed} done in {(time.time()-t1)/60:.1f} min, best epoch {r['best_epoch']}")

    # ---- report ----
    lines = [f"Official CodiEsp test set: {nt} notes with at least one of the 50 codes (threshold 0.5, and the single global "
             f"threshold chosen on the cross-validation predictions)", "",
             f"{'model':26s}{'thr':>6s}{'micro_F1':>10s}{'macro_F1':>10s}{'micro_AP':>10s}{'macro_AP':>10s}{'ECE':>8s}{'Brier':>8s}"]
    probs = {}
    for seed in seeds:
        for name in names:
            path = os.path.join(E.OUT, "test", f"{name}_seed{seed}.pkl")
            if not os.path.exists(path):
                continue
            p = pickle.load(open(path, "rb"))["probs"]; probs[(name, seed)] = p
            tcv = cv_threshold(name, seed, a.k, n, nl, D["Y"])
            for thr, tag in ((0.5, ""), (tcv, " (CV thr)")):
                m = metrics(Yt, p, thr)
                lines.append(f"{name + f' [seed {seed}]' + tag:26s}{thr:6.2f}{m['micro_F1']:10.4f}{m['macro_F1']:10.4f}{m['micro_AP']:10.4f}{m['macro_AP']:10.4f}{m['ECE']:8.4f}{m['Brier']:8.4f}")
    if len(seeds) > 1:
        for name in names:
            ps = [probs[(name, s)] for s in seeds if (name, s) in probs]
            if len(ps) > 1:
                m = metrics(Yt, np.mean(ps, 0), 0.5)
                lines.append(f"{name + ' [seed avg]':26s}{0.5:6.2f}{m['micro_F1']:10.4f}{m['macro_F1']:10.4f}{m['micro_AP']:10.4f}{m['macro_AP']:10.4f}{m['ECE']:8.4f}{m['Brier']:8.4f}")
    base = E.BASELINE
    for seed in seeds:
        for name in names:
            if name != base and (name, seed) in probs and (base, seed) in probs:
                d = E.boot_diff(Yt, probs[(base, seed)], probs[(name, seed)])
                lines.append("")
                lines.append(f"paired bootstrap, {name} - {base} [seed {seed}], 95% CI over test notes:")
                for mm in ("micro", "macro"):
                    v = d[mm]; lines.append(f"  {mm}-F1 {v[0]:+.4f}  [{v[1]:+.3f}, {v[2]:+.3f}] {'*' if v[3] else ''}")
    txt = "\n".join(lines); print(txt)
    os.makedirs(os.path.join(E.OUT, "report"), exist_ok=True)
    open(os.path.join(E.OUT, "report", "official_test.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
