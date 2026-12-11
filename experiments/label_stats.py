"""Why the top-50 codes? Counts only (no note text). Reports, for the train + dev partitions of CodiEsp:
 how many distinct diagnosis codes occur, how many are frequent enough to learn, and what share of all code assignments
 and of all notes the top-N codes cover (codes ranked by TRAIN counts, as in the experiments).
Usage: python label_stats.py   (run in the folder that holds icd_out/)"""
import os, sys
from collections import Counter
import icd_experiments as E

def stats(tr, dv):
    allrows = tr + dv
    cnt_notes = Counter(c for _, c in set(allrows))              # number of notes carrying each code
    n_notes = len({(d) for d, _ in allrows}); n_assign = len(set(allrows))
    rank = [c for c, _ in Counter(c for _, c in tr).most_common()]  # ranked by TRAIN counts
    L = ["notes with at least one diagnosis code: %d | distinct codes: %d | code assignments: %d" % (n_notes, len(cnt_notes), n_assign), ""]
    L.append("codes by number of notes that carry them")
    for k in (1, 2, 5, 10, 17, 25, 50, 100):
        L.append("  carried by >= %3d notes: %4d codes" % (k, sum(v >= k for v in cnt_notes.values())))
    L += ["", "coverage of the top-N codes (ranked on train counts)", "  %5s %24s %20s %24s" % ("N", "share of assignments", "share of notes (>=1)", "min notes for a code")]
    byd = {}
    for d, c in set(allrows): byd.setdefault(d, set()).add(c)
    for N in (10, 25, 50, 100, 200, len(rank)):
        top = set(rank[:N])
        cov = sum(c in top for _, c in set(allrows)) / n_assign
        notes = sum(bool(cs & top) for cs in byd.values()) / n_notes
        L.append("  %5d %23.1f%% %19.1f%% %24d" % (N, 100 * cov, 100 * notes, min(cnt_notes[c] for c in rank[:N])))
    return "\n".join(L)

if __name__ == "__main__":
    root = E.ensure_raw()
    txt = stats(E.read_labels(root, "train"), E.read_labels(root, "dev")); print(txt)
    os.makedirs(os.path.join(E.OUT, "report"), exist_ok=True)
    open(os.path.join(E.OUT, "report", "label_stats.txt"), "w").write(txt + "\n")
