"""Paired bootstrap between any two finished configurations (same seed, same folds), B minus A, micro- and macro-F1 at 0.5.
Usage: python compare.py [--seed 42] [--pairs a:b,c:d]   (pairs are A:B; default = the language and encoder contrasts of the paper)
Prints numbers only."""
import os, sys, numpy as np
import icd_experiments as E

arg = lambda f, d: sys.argv[sys.argv.index(f) + 1] if f in sys.argv else d
tiny = "--tiny" in sys.argv
if tiny: E.OUT = os.path.join(E.OUT, "tiny")
seed = int(arg("--seed", 42))
default = "x25_xlmr_en:x25_xlmr_es,long_xlmr_en:long_xlmr_es,base_en:x25_xlmr_es,x25_xlmr_es:long_beto,long_beto:long_es,x25_xlmr_es:long_es,base_en:long_es"
pairs = [p.split(":") for p in arg("--pairs", default).split(",")]
D = E.load(tiny); Y = D["Y"]; n, L = Y.shape
lines = ["paired bootstrap (2000), seed %d, B minus A; * = 95%% interval excludes 0" % seed,
         "%-44s %9s %20s %9s %20s" % ("A -> B", "dMicro", "95% CI", "dMacro", "95% CI")]
for a, b in pairs:
    pa, _ = E.load_oof(a, seed, 5, n, L); pb, _ = E.load_oof(b, seed, 5, n, L)
    if pa is None or pb is None:
        lines.append("%-44s (not finished for seed %d)" % (a + " -> " + b, seed)); continue
    r = E.boot_diff(Y, pa, pb)
    f = lambda m: ("%+.3f%s" % (r[m][0], "*" if r[m][3] else " "), "[%+.3f,%+.3f]" % (r[m][1], r[m][2]))
    lines.append("%-44s %9s %20s %9s %20s" % (a + " -> " + b, *f("micro"), *f("macro")))
txt = "\n".join(lines); print(txt)
os.makedirs(os.path.join(E.OUT, "report"), exist_ok=True)
open(os.path.join(E.OUT, "report", "compare_seed%d.txt" % seed), "w").write(txt + "\n")
