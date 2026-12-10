"""Machine translation vs LLM translation of the same official test notes.

Trains each English config on the 649-note pool (same recipe as official_test.py) and scores the SAME test notes twice:
once on the distributed machine translation (text_files_en) and once on a folder of alternative English translations.
Only notes present in --alt_dir are scored. Paired comparison on identical notes.

  python translation_test.py --alt_dir llm_en --configs base_en,long_en --seeds 42
  python translation_test.py --tiny
"""
import argparse, glob, os, pickle, sys, time
import numpy as np
import icd_experiments as E
import official_test as O


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alt_dir", default="llm_en"); ap.add_argument("--configs", default="base_en,long_en")
    ap.add_argument("--seeds", default="42"); ap.add_argument("--labels", default=None); ap.add_argument("--tiny", action="store_true")
    a = ap.parse_args()
    if a.tiny:
        E.OUT = os.path.join(E.OUT, "tiny")
    names, seeds = a.configs.split(","), [int(s) for s in a.seeds.split(",")]
    D = E.load(a.tiny); n, nl = len(D["Y"]), D["Y"].shape[1]
    os.makedirs(os.path.join(E.OUT, "test"), exist_ok=True)
    lang = E.CONFIGS[names[0]]["lang"]
    assert all(E.CONFIGS[c]["lang"] == lang for c in names), "use configs that read the same text version"

    if a.tiny:
        r = np.random.RandomState(2); k = 12
        ids = [f"t{i}" for i in range(k)]
        Yt = (r.rand(k, nl) < 0.1).astype(np.float32); Yt[np.arange(k), r.randint(0, nl, k)] = 1
        L = D["X"][lang].shape[1]
        Xmt = np.full((k, L, E.CHUNK), D["pad"][lang], dtype=np.int64); Xmt[:, :2, :] = r.randint(5, 900, (k, 2, E.CHUNK))
        Xalt = Xmt.copy(); Xalt[:, 1, :] = r.randint(5, 900, (k, E.CHUNK))
    else:
        root = E.find_root()
        lab = a.labels or O.find_gold_labels(root)
        if not lab:
            O.download_gold(); lab = O.find_gold_labels(root)
        if not lab:
            sys.exit("gold test labels not found")
        per, _ = O.read_test_labels(lab, D["top"])
        ids = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(a.alt_dir, "*.txt")))
        ids = [i for i in ids if i in per]
        if not ids:
            sys.exit(f"no notes in {a.alt_dir} match test notes that carry one of the 50 codes")
        idx = {c: i for i, c in enumerate(D["top"])}
        Yt = np.zeros((len(ids), nl), dtype=np.float32)
        for i, d in enumerate(ids):
            for c in per[d]:
                Yt[i, idx[c]] = 1
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(E.ENC[lang])
        mt_dir = O.test_text_dir(root, lang)
        if mt_dir is None:
            sys.exit("distributed English test text not found")

        def enc(folder):
            arr = np.full((len(ids), E.MAX_CHUNKS, E.CHUNK), tok.pad_token_id, dtype=np.int64)
            for i, d in enumerate(ids):
                t = open(os.path.join(folder, d + ".txt"), encoding="utf-8").read()
                x = tok.encode(t, add_special_tokens=False)[: E.MAX_CHUNKS * E.CHUNK]
                arr[i].reshape(-1)[: len(x)] = x
            return arr
        Xmt, Xalt = enc(mt_dir), enc(a.alt_dir)
        E.log(f"{len(ids)} notes; MT text from {mt_dir}; alternative text from {a.alt_dir}")
    k = len(ids)
    E.log(f"scoring {k} notes, {Yt.sum()/k:.2f} codes/note")

    for seed in seeds:
        for name in names:
            path = os.path.join(E.OUT, "test", f"trans_{name}_seed{seed}.pkl")
            if os.path.exists(path):
                old = pickle.load(open(path, "rb"))
                if old.get("ids") == ids:
                    continue
            cfg = E.CONFIGS[name]
            perm = np.random.RandomState(seed).permutation(n); nv = max(int(n * 0.10), 2)
            va, fit = perm[:nv], perm[nv:]
            X = np.concatenate([D["X"][lang], Xmt, Xalt]); Y = np.concatenate([D["Y"], Yt, Yt])
            ho = np.arange(n, n + 2 * k)
            E.log(f"[{name}] seed {seed}: fit={len(fit)} inner-val={len(va)}; scoring {k} notes twice")
            r = E.train_fold(cfg, seed, X, Y, fit, va, ho, D["pad"][lang], a.tiny)
            p = r["probs"]; pickle.dump(dict(ids=ids, p_mt=p[:k], p_alt=p[k:], best_epoch=r["best_epoch"]), open(path, "wb"))

    lines = [f"Same {k} official test notes scored on the distributed machine translation (MT) and on the alternative translation (ALT); threshold 0.5", "",
             f"{'model':22s}{'text':6s}{'micro_F1':>10s}{'macro_F1':>10s}{'micro_AP':>10s}{'TP':>6s}{'FP':>6s}{'FN':>6s}"]
    for seed in seeds:
        for name in names:
            path = os.path.join(E.OUT, "test", f"trans_{name}_seed{seed}.pkl")
            if not os.path.exists(path):
                continue
            R = pickle.load(open(path, "rb"))
            for tag, p in (("MT", R["p_mt"]), ("ALT", R["p_alt"])):
                m = O.metrics(Yt, p, 0.5); pr = p > 0.5; yb = Yt > .5
                lines.append(f"{name + f' [s{seed}]':22s}{tag:6s}{m['micro_F1']:10.4f}{m['macro_F1']:10.4f}{m['micro_AP']:10.4f}{int((pr&yb).sum()):6d}{int((pr&~yb).sum()):6d}{int((~pr&yb).sum()):6d}")
            d = E.boot_diff(Yt, R["p_mt"], R["p_alt"])
            lines.append(f"   ALT - MT, paired bootstrap over notes: micro-F1 {d['micro'][0]:+.4f} [{d['micro'][1]:+.3f}, {d['micro'][2]:+.3f}]  macro-F1 {d['macro'][0]:+.4f} [{d['macro'][1]:+.3f}, {d['macro'][2]:+.3f}]")
    txt = "\n".join(lines); print(txt)
    os.makedirs(os.path.join(E.OUT, "report"), exist_ok=True)
    open(os.path.join(E.OUT, "report", "translation_test.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
