"""Does truncation matter? Compares F1 on notes that fill the whole 1,280-token window (truncated or exactly full, for the model's own tokenizer)
with notes that fit, using the saved out-of-fold predictions. Descriptive only: long notes also carry more codes, so a gap is not proof of an effect.
Prints counts and F1 only (no note text).  Usage: python trunc_analysis.py [--tiny] [--configs base_en,long_en,long_es,long_beto] [--seeds 42,100]"""
import os, sys, glob, numpy as np
import icd_experiments as E

arg = lambda f, d: sys.argv[sys.argv.index(f) + 1] if f in sys.argv else d
tiny = "--tiny" in sys.argv
if tiny: E.OUT = os.path.join(E.OUT, "tiny")
configs = [c for c in arg("--configs", "base_en,long_en,long_es,long_beto,x25_xlmr_en,x25_xlmr_es").split(",") if c]
D = E.load(tiny); Y = D["Y"]; n, L = Y.shape; k = 5
found = sorted({int(os.path.basename(p).split("_seed")[1].split("_")[0]) for p in glob.glob(os.path.join(E.OUT, "folds", "*.pkl"))})
seeds = [int(s) for s in arg("--seeds", ",".join(map(str, found))).split(",") if s]
out = ["micro-F1 / macro-F1 at threshold 0.5 on out-of-fold predictions; 'long' = note fills the whole window for that model's tokenizer",
       "%-14s %-5s %12s %20s %20s %14s" % ("config", "seed", "notes long/all", "F1 long (mi/ma)", "F1 short (mi/ma)", "codes/note l/s")]
for name in configs:
    cfg = E.CONFIGS.get(name)
    if cfg is None: continue
    X, pad = D["X"][cfg["lang"]], D["pad"][cfg["lang"]]
    long_ = (X != pad).reshape(n, -1).sum(1) >= X.shape[1] * X.shape[2]
    for s in seeds:
        oof, _ = E.load_oof(name, s, k, n, L)
        if oof is None: continue
        tp, fp, fn = E.counts(Y, oof)
        cell = lambda m: ("%.3f / %.3f" % E.f1_from(tp, fp, fn, m.astype(float))) if m.sum() else "n/a"
        out.append("%-14s %-5d %12s %20s %20s %14s" % (name, s, "%d/%d" % (long_.sum(), n), cell(long_), cell(~long_),
                   "%.2f / %.2f" % (Y[long_].sum(1).mean() if long_.any() else 0, Y[~long_].sum(1).mean() if (~long_).any() else 0)))
txt = "\n".join(out); print(txt)
os.makedirs(os.path.join(E.OUT, "report"), exist_ok=True)
open(os.path.join(E.OUT, "report", "trunc_analysis.txt"), "w").write(txt + "\n")
