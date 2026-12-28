#!/usr/bin/env python
"""
Train the final deployed model and save it as a self-contained folder (weights, encoder config, tokenizer, code list).

Default model = the paper's best single configuration, clinical Spanish RoBERTa + PLM-ICD head ("long_es"), same recipe as the
official-test run: fit on 585 of the 649 notes, 64 notes pick the best epoch (macro-F1 at 0.5), seed 42.
With --config base_en it trains the paper's English baseline instead (PubMedBERT on the English translations, 8 epochs,
constant learning rate), saved by default to final_model_en. No test notes are used. Weights are saved in float16.

Run on Kaggle (GPU T4, Internet ON) from the experiments folder, AFTER `python icd_experiments.py prep` has built the cache:
    !python /kaggle/working/medical-coding-bias-fix-/deploy/train_final.py
Output: /kaggle/working/final_model/   -> upload ALL files in it to the Hugging Face Space (folder `model/`).

Smoke test on CPU with a tiny random model:  python train_final.py --tiny
"""
import argparse, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "experiments"))
import icd_experiments as E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiny", action="store_true", help="CPU smoke test with a random 2-layer model")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    ap.add_argument("--config", default="long_es", choices=["long_es", "base_en"])
    a = ap.parse_args()
    folder = "final_model" if a.config == "long_es" else "final_model_en"
    out = a.out or (f"/kaggle/working/{folder}" if os.path.isdir("/kaggle/working") else os.path.abspath(folder))
    os.makedirs(out, exist_ok=True)

    if a.tiny:
        E.OUT = os.path.join(E.OUT, "tiny")
    E.prep(a.tiny)                                    # builds the token cache if it does not exist yet
    D = E.load(a.tiny); n = len(D["Y"])
    cfg = E.CONFIGS[a.config]; lang = cfg["lang"]
    perm = np.random.RandomState(a.seed).permutation(n); nv = max(int(n * 0.10), 2)
    va, fit = perm[:nv], perm[nv:]
    E.log(f"final model: fit={len(fit)} checkpoint-selection={len(va)} (seed {a.seed}), {cfg['epochs'] if not a.tiny else 2} epochs ({a.config})")

    # capture the model object that train_fold builds; train_fold reloads the BEST epoch into it before returning
    box = {}
    real_make = E.make_model
    def capture(*args, **kw):
        m = real_make(*args, **kw); box["m"] = m; return m
    E.make_model = capture

    t0 = time.time()
    r = E.train_fold(cfg, a.seed, D["X"][lang], D["Y"], fit, va, va[:8], D["pad"][lang], a.tiny)
    E.log(f"trained in {(time.time()-t0)/60:.1f} min; best epoch {r['best_epoch']}")

    model = box["m"].cpu().eval()
    state = {k: (v.half() if v.is_floating_point() else v) for k, v in model.state_dict().items()}
    import torch
    torch.save(state, os.path.join(out, "model_fp16.pt"))
    model.encoder.config.save_pretrained(out)         # encoder architecture only (no pretrained weights needed at load time)
    json.dump(dict(codes=D["top"], chunk=E.CHUNK, max_chunks=E.MAX_CHUNKS, pad_id=int(D["pad"][lang]),
                   encoder=E.ENC[lang], best_epoch=int(r["best_epoch"]), seed=a.seed, n_fit=int(len(fit)), n_val=int(len(va))),
              open(os.path.join(out, "meta.json"), "w"), indent=1)
    if not a.tiny:
        from transformers import AutoTokenizer
        AutoTokenizer.from_pretrained(E.ENC[lang]).save_pretrained(out)
    E.log("saved to", out, "->", sorted(os.listdir(out)))


if __name__ == "__main__":
    main()
