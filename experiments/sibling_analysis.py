#!/usr/bin/env python
"""
Sibling-code analysis on finished cross-validation runs (CPU only; needs icd_out/folds and icd_out/cache).
Sibling pairs = codes sharing the same 3-character ICD parent (e.g. r59.0 / r59.9), or --pairs a:b,c:d.
For notes where EXACTLY ONE code of a pair is true, each model's outcome is: correct (predicts only the true code),
swapped (predicts only the other sibling), both, or neither (threshold 0.5). Also reports F1 over the pair codes.
  python sibling_analysis.py            # uses everything found in icd_out/folds
"""
import argparse, glob, os, sys, itertools
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import icd_experiments as ice


def find_pairs(top, explicit):
    if explicit:
        return [tuple(p.split(":")) for p in explicit.split(",")]
    groups = {}
    for c in top:
        groups.setdefault(c.split(".")[0], []).append(c)
    return [p for g in groups.values() if len(g) > 1 for p in itertools.combinations(g, 2)]


def outcomes(Y, P, ia, ib, thr=0.5):
    ya, yb = Y[:, ia] > .5, Y[:, ib] > .5; pa, pb = P[:, ia] > thr, P[:, ib] > thr
    single = ya ^ yb
    true_a = ya & ~yb; pred_true = np.where(true_a, pa, pb); pred_other = np.where(true_a, pb, pa)
    return single, single & pred_true & ~pred_other, single & ~pred_true & pred_other, single & pred_true & pred_other, single & ~pred_true & ~pred_other


def exclusion(Y, P, pairs, idx, tau, k=5, seed=0):
    """No-training fix for 'both' errors. For a pair that is rarely true together (co-occurrence among notes having either code
    < tau, measured on the TRAINING folds only), if a held-out note gets both codes predicted, keep only the more probable one."""
    from sklearn.model_selection import KFold
    P2, applied = P.copy(), []
    for tr, ho in KFold(k, shuffle=True, random_state=seed).split(np.arange(len(Y))):
        for x, y in pairs:
            ia, ib = idx[x], idx[y]; a, b = Y[tr, ia] > .5, Y[tr, ib] > .5; union = (a | b).sum()
            if union == 0 or (a & b).sum() / union >= tau:
                continue
            applied.append((x, y))
            both = (P[ho, ia] > .5) & (P[ho, ib] > .5); lower = np.where(P[ho, ia] >= P[ho, ib], ib, ia)
            rows_ = ho[both]
            P2[rows_, lower[both]] = np.minimum(P2[rows_, lower[both]], 0.4999)
    return P2, sorted(set(applied))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pairs", default=""); ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--tau", type=float, default=0.15, help="exclusion applies to pairs with co-occurrence below this")
    ap.add_argument("--tiny", action="store_true"); ap.add_argument("--out", default=None); ap.add_argument("--nboot", type=int, default=2000)
    a = ap.parse_args()
    if a.out: ice.OUT = a.out
    D = ice.load(a.tiny); Y, top = D["Y"], D["top"]; n, L = Y.shape
    seeds = sorted({int(os.path.basename(p).split("_seed")[1].split("_")[0]) for p in glob.glob(os.path.join(ice.OUT, "folds", "*.pkl"))})
    rows, avg = {}, {}
    for name in ice.CONFIGS:
        ps = []
        for s in seeds:
            o, _ = ice.load_oof(name, s, a.k, n, L)
            if o is not None:
                rows[f"{name} [seed {s}]"] = o; ps.append(o)
        if ps:
            avg[name] = np.mean(ps, axis=0)
            if len(ps) > 1: rows[f"{name} [{len(ps)}-seed avg]"] = avg[name]
    for en, members in ice.ENSEMBLES.items():
        if all(m in avg for m in members): rows[en] = np.mean([avg[m] for m in members], axis=0)
    pairs = [(x, y) for x, y in find_pairs(top, a.pairs) if x in top and y in top]
    if not pairs: sys.exit("no sibling pairs found; pass --pairs a:b,c:d")
    idx = {c: i for i, c in enumerate(top)}; cols = sorted({idx[c] for p in pairs for c in p})
    print(f"{len(pairs)} sibling pairs, {len(cols)} codes:")
    for x, y in pairs:
        ya, yb = Y[:, idx[x]] > .5, Y[:, idx[y]] > .5
        print(f"  {x:<8}{y:<8} only {x}: {int((ya&~yb).sum()):>3}  only {y}: {int((yb&~ya).sum()):>3}  both: {int((ya&yb).sum()):>3}")
    base = next((k for k in rows if k.startswith(ice.BASELINE + " [") and "avg" in k), next((k for k in rows if k.startswith(ice.BASELINE)), None))
    table = []
    print(f"\n{'model':<30}{'cases':>6}{'correct':>9}{'swapped':>9}{'both':>7}{'neither':>9}{'F1(pair codes)':>16}")
    for lab, P in rows.items():
        tot = np.zeros(5)
        for x, y in pairs:
            o = outcomes(Y, P, idx[x], idx[y]); tot += [m.sum() for m in o]
        c = tot[0] if tot[0] else 1
        tp, fp, fn = ice.counts(Y[:, cols], P[:, cols]); d = 2 * tp.sum(0) + fp.sum(0) + fn.sum(0)
        f1 = float(np.mean(np.where(d > 0, 2 * tp.sum(0) / np.maximum(d, 1e-9), 0)))
        table.append((lab, tot, f1))
        print(f"{lab:<30}{int(tot[0]):>6}{tot[1]/c:>9.3f}{tot[2]/c:>9.3f}{tot[3]/c:>7.3f}{tot[4]/c:>9.3f}{f1:>16.3f}")
    if base:                                     # paired bootstrap over notes: F1 over pair codes, model - baseline
        rng = np.random.default_rng(0); A = ice.counts(Y[:, cols], rows[base][:, cols])
        def f1w(C, w):
            tp, fp, fn = (w @ C[0], w @ C[1], w @ C[2]); d = 2 * tp + fp + fn
            return float(np.mean(np.where(d > 0, 2 * tp / np.maximum(d, 1e-9), 0)))
        ws = [np.bincount(rng.integers(0, n, n), minlength=n).astype(float) for _ in range(a.nboot)]
        print(f"\nF1 over pair codes, model minus {base} (95% paired bootstrap; * excludes 0)")
        for lab, P in rows.items():
            if lab == base: continue
            B = ice.counts(Y[:, cols], P[:, cols]); d = np.array([f1w(B, w) - f1w(A, w) for w in ws]); lo, hi = np.percentile(d, [2.5, 97.5])
            print(f"  {lab:<30}{f1w(B, np.ones(n)) - f1w(A, np.ones(n)):+.3f}  [{lo:+.3f},{hi:+.3f}]{' *' if lo > 0 or hi < 0 else ''}")
    # ---- exclusion post-processing (cross-fitted), reported next to the same model without it
    print(f"\nExclusion rule (pairs with co-occurrence < {a.tau} on the training folds; keep the more probable sibling when both are predicted)")
    print(f"{'model':<30}{'F1 before':>10}{'F1 after':>10}{'diff':>8}{'  95% CI':>20}{'both before':>13}{'after':>7}")
    rng = np.random.default_rng(1)
    for lab, P in rows.items():
        P2, applied = exclusion(Y, P, pairs, idx, a.tau)
        if not applied or np.array_equal(P, P2):
            continue
        def f1c(Pm, w):
            tp, fp, fn = [w @ m for m in ice.counts(Y[:, cols], Pm[:, cols])]; d = 2 * tp + fp + fn
            return float(np.mean(np.where(d > 0, 2 * tp / np.maximum(d, 1e-9), 0)))
        A, B = ice.counts(Y[:, cols], P[:, cols]), ice.counts(Y[:, cols], P2[:, cols])
        def f1w(C, w):
            tp, fp, fn = (w @ C[0], w @ C[1], w @ C[2]); d = 2 * tp + fp + fn
            return float(np.mean(np.where(d > 0, 2 * tp / np.maximum(d, 1e-9), 0)))
        d = []
        for _ in range(a.nboot):
            w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float); d.append(f1w(B, w) - f1w(A, w))
        lo, hi = np.percentile(d, [2.5, 97.5]); one = np.ones(n)
        bb = sum(outcomes(Y, P, idx[x], idx[y])[3].sum() for x, y in pairs); ba = sum(outcomes(Y, P2, idx[x], idx[y])[3].sum() for x, y in pairs)
        tot = sum(outcomes(Y, P, idx[x], idx[y])[0].sum() for x, y in pairs)
        print(f"{lab:<30}{f1w(A, one):10.3f}{f1w(B, one):10.3f}{f1w(B, one) - f1w(A, one):+8.3f}  [{lo:+.3f},{hi:+.3f}]{' *' if lo > 0 or hi < 0 else '  '}{bb/tot:13.3f}{ba/tot:7.3f}")
    if rows:
        print("pairs the rule applied to (varies by fold):", sorted({tuple(p) for p in exclusion(Y, next(iter(rows.values())), pairs, idx, a.tau)[1]}))
    os.makedirs(os.path.join(ice.OUT, "report"), exist_ok=True)
    with open(os.path.join(ice.OUT, "report", "sibling_summary.csv"), "w") as fh:
        fh.write("model,cases,correct,swapped,both,neither,F1_pair_codes\n")
        for lab, t, f1 in table:
            c = t[0] if t[0] else 1; fh.write(f"{lab},{int(t[0])},{t[1]/c:.4f},{t[2]/c:.4f},{t[3]/c:.4f},{t[4]/c:.4f},{f1:.4f}\n")
    print("\nsaved", os.path.join(ice.OUT, "report", "sibling_summary.csv"))


if __name__ == "__main__":
    main()
