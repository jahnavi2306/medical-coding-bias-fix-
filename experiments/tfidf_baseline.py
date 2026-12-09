#!/usr/bin/env python
"""
Classical baseline on the SAME notes and the SAME folds as icd_experiments.py: TF-IDF + one logistic regression per code.
It runs on CPU in a few minutes. Output files have the same format as the neural runs, so
`python icd_experiments.py report` includes it automatically (config names: tfidf_en, tfidf_es).

  python tfidf_baseline.py --seeds 42,100 --lang en
  python tfidf_baseline.py --seeds 42,100 --lang es      # same model on the original Spanish notes
"""
import argparse, os, pickle, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import icd_experiments as ice   # reuses the data root finder, folds and output paths


def run_fold(texts_tr, Y_tr, texts_ho, C):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=True)
    A, B = vec.fit_transform(texts_tr), vec.transform(texts_ho)      # vocabulary learned from training notes only
    P = np.zeros((B.shape[0], Y_tr.shape[1]), dtype=np.float32)
    for j in range(Y_tr.shape[1]):
        if Y_tr[:, j].sum() == 0:
            continue
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=2000, solver="liblinear")
        clf.fit(A, Y_tr[:, j]); P[:, j] = clf.predict_proba(B)[:, 1]
    return P


def run(texts, Y, seeds, k, C, out_dir, lang="en"):
    os.makedirs(out_dir, exist_ok=True)
    cfg = dict(kind="tfidf_lr", C=C, ngram=(1, 2), min_df=2, class_weight="balanced", lang=lang)
    tag = ice.cfg_tag(cfg, k, False)
    for seed in seeds:
        for f, (tr, ho) in enumerate(ice.folds_for(len(Y), seed, k)):
            P = run_fold([texts[i] for i in tr], Y[tr], [texts[i] for i in ho], C)
            pickle.dump(dict(probs=P, best_epoch=0, history=[], ho=ho, tag=tag),
                        open(os.path.join(out_dir, f"tfidf_{lang}_seed{seed}_fold{f}.pkl"), "wb"))
            print(f"tfidf_{lang} seed {seed} fold {f} done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--C", type=float, default=10.0)
    ap.add_argument("--lang", default="en", choices=["en", "es"])
    a = ap.parse_args()
    D = ice.load(False)
    root = ice.ensure_raw()
    texts = [open(os.path.join(root, s, ice.TEXT_DIR[a.lang], d + ".txt"), encoding="utf-8").read() for s, d in D["docs"]]
    run(texts, D["Y"], [int(s) for s in a.seeds.split(",")], a.k, a.C, os.path.join(ice.OUT, "folds"), a.lang)
