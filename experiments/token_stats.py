"""Truncation statistics per encoder/text, read from the cached token arrays (no tokenizer download, no note text printed).
Notes are cut at 10 chunks x 128 tokens = 1280 tokens. A note is counted as 'at the limit' when all 1280 positions are filled,
which means it was either truncated or exactly full; the true length before cutting is not stored in the cache.
Usage: python token_stats.py [--tiny]   (run in the folder that holds icd_out/)"""
import os, sys, pickle, numpy as np
import icd_experiments as E

tiny = "--tiny" in sys.argv
if tiny: E.OUT = os.path.join(E.OUT, "tiny")
d = pickle.load(open(os.path.join(E.OUT, "cache", "tiny.pkl" if tiny else "data.pkl"), "rb"))
names = {"en": "PubMedBERT, English text", "es": "Clinical RoBERTa, Spanish text", "es_beto": "BETO, Spanish text",
         "xlmr_en": "XLM-RoBERTa, English text", "xlmr_es": "XLM-RoBERTa, Spanish text"}
lines = ["tokens kept per note (max %d), and share of notes that fill the whole window" % (d["X"]["en"].shape[1] * d["X"]["en"].shape[2]),
         "%-32s %7s %7s %9s %12s" % ("model / text", "mean", "median", "p90", "at limit (%)")]
for k in ["en", "es", "es_beto", "xlmr_en", "xlmr_es"]:
    X = d["X"][k]; pad = d["pad"][k]
    n = (X != pad).reshape(len(X), -1).sum(1)
    cap = X.shape[1] * X.shape[2]
    lines.append("%-32s %7.0f %7.0f %9.0f %11.1f%%" % (names[k], n.mean(), np.median(n), np.percentile(n, 90), 100 * (n >= cap).mean()))
txt = "\n".join(lines); print(txt)
os.makedirs(os.path.join(E.OUT, "report"), exist_ok=True)
open(os.path.join(E.OUT, "report", "token_stats.txt"), "w").write(txt + "\n")
