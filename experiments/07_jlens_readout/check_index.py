"""Experiment 07: off-by-one check for the J-lens layer index, with the fitter's own estimator.  Env: interp, coe9.

    HF_HOME=/data/coe9/hf_cache python experiments/07_jlens_readout/check_index.py

Why: run.py's C2 compared ONE position of ONE prompt with the averaged J; a single-context Jacobian is far from the
average (cos ~0.3 for every k), so it could not separate k = 18, 19, 20.
Here: for each text, add eps·u to the OUTPUT of model.layers[19] at ALL source positions t >= 16 at once and measure
    D(u) = [ sum_{t'} out_27[t'](+eps) - sum_{t'} out_27[t'](-eps) ] / (2 eps n_src)
To first order D(u) = mean_t sum_{t'>=t} (d out_27[t'] / d out_19[t]) u, which is the fitter's estimator for J_19 u
on this text (jlens/fitting.py docstring). Average D over 40 texts and compare with J_k u for k = 15..23.
If the lens index k means "output of block k" (= hidden_states[k+1]), the cosine peaks at k = 19.
If it meant hidden_states[k] (= output of block k-1), it would peak at k = 20.
Texts: 20 + 20 model answers from experiment 02 (no-prompt and evil-prompt), raw text without chat template,
first 128 tokens (the lenses were fitted on 128-token WikiText prompts, no chat template).
"""
import json
import os
import sys

import pandas as pd
import torch

REPO = "/data/coe9/unpersona"
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "experiments", "07_jlens_readout"))
from unpersona.model import load_model                                              # noqa: E402
from unpersona.vectors import load_vectors                                          # noqa: E402
from run import load_lenses                                                         # noqa: E402

E2 = "/data/coe9/artifacts/unpersona/exp02_zero_ablation"
OUT = "/data/coe9/artifacts/unpersona/exp07_jlens_readout"
HERE = os.path.dirname(os.path.abspath(__file__))
K_SRC, SKIP, T, EPS = 19, 16, 128, 4.0
torch.manual_seed(0)


def main():
    model = load_model()
    hf, tok = model._module, model.tokenizer
    lenses = load_lenses()
    ev = load_vectors("evil", "response_avg").float()                                # [29, 3584]
    dirs = {"v20": ev[20] / ev[20].norm()} | {f"rand{i}": (lambda r: r / r.norm())(torch.randn(3584)) for i in range(3)}
    texts = list(pd.read_csv(f"{E2}/noprompt_base.csv").answer[:20]) + list(pd.read_csv(f"{E2}/evil_base.csv").answer[:20])
    D = {d: torch.zeros(3584, device=hf.device) for d in dirs}
    n_used = 0
    for text in texts:
        ids = tok(str(text), return_tensors="pt").input_ids[:, :T].to(hf.device)
        if ids.shape[1] < SKIP + 16:
            continue
        n_src = ids.shape[1] - SKIP
        n_used += 1
        for dn, u in dirs.items():
            u = u.to(hf.device)
            s_out = []
            for s in (+1, -1):
                def add(m, i, o, s=s):
                    h = o[0] if isinstance(o, tuple) else o
                    h = h.clone(); h[0, SKIP:] += (s * EPS * u).to(h.dtype)
                    return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
                rec = {}
                h1 = hf.model.layers[K_SRC].register_forward_hook(add)
                h2 = hf.model.layers[27].register_forward_hook(
                    lambda m, i, o: rec.__setitem__(27, (o[0] if isinstance(o, tuple) else o).detach()))
                try:
                    with torch.no_grad():
                        hf(ids)
                finally:
                    h1.remove(); h2.remove()
                s_out.append(rec[27][0].float().sum(0))                              # [3584] sum over target positions
            D[dn] += (s_out[0] - s_out[1]) / (2 * EPS * n_src)
    res = {"n_texts": n_used, "eps": EPS, "k_src_block_output": K_SRC, "cos": {}}
    for dn, u in dirs.items():
        d = D[dn] / n_used
        for ln, L in lenses.items():
            row = {k: torch.cosine_similarity(d, L["J"][k].float().to(hf.device) @ u.to(hf.device), 0).item()
                   for k in range(15, 24)}
            res["cos"][f"{dn}|{ln}"] = row
            best = max(row, key=row.get)
            print(f"{dn:6s} {ln:8s} best k = {best}  " + "  ".join(f"J_{k}:{c:.3f}" for k, c in row.items()))
    json.dump(res, open(f"{OUT}/check_index.json", "w"), indent=1)
    json.dump(res, open(f"{HERE}/check_index.json", "w"), indent=1)


if __name__ == "__main__":
    main()
