"""Experiment 07 step A: Jacobian-lens (J-lens) readout of the evil persona vectors.  Env: interp, coe9.

    HF_HOME=/data/coe9/hf_cache python experiments/07_jlens_readout/run.py

J-lens (Gurnee et al. 2026; reference code github.com/anthropics/jacobian-lens):
    J_k     = E[ d h_final / d h_k ]                       [3584, 3584]  one per source block k = 0..26
    lens(h) = W_U · norm(J_k h)                            [152064]      one score per vocab token
    W_U = lm_head.weight [152064, 3584]; norm = model.model.norm (RMSNorm, gamma [3584])

INDEXING (the trap). The jlens code hooks the OUTPUT of model.layers[k]. Our persona vectors are indexed by
HF hidden_states:  hidden_states[l] = output of block l-1.   So
    J-lens source layer k   <->   hidden_states[k + 1]   <->   persona vector row vec[k + 1]
    v̂_20 (the standard evil direction) = vec[20] / |vec[20]|   ->   J_19.
    The lens target is the output of block 27 (pre-norm, = what the final norm reads). vec[28] is post-norm, so
    rows 1..27 of vec are read through J_0..J_26; row 28 is skipped.
Checked below, not assumed:
    C1  hidden_states[k+1] == output of model.layers[k] (exact), and hidden_states[28] == norm(output of block 27).
    C2  finite-difference Jacobian at block 19 output: perturb h by ±eps·u at one position, measure the change of
        sum_{t'>=t} out_27[t'] (the same reduction the fitter uses). Its cosine with J_k u should peak at k = 19,
        not at 18 or 20 (the off-by-one discriminator).
    C3  known answer from the jlens README: "...the country shaped like a boot is" -> Italy-related tokens at
        middle layers (J-lens), where the logit lens is noisier.
    C4  J-lens and logit lens should agree closely at the last source layer (paper sec. 2.4).
Readouts (step A, no prompt involved):
    R1  for l = 1..27: lens(+v̂_l) and lens(-v̂_l) through J_{l-1}; logit-lens baseline (J = I) alongside.
    R2  two random unit directions through J_19 (what a meaningless direction reads out as).
Ranking is invariant to a positive rescale of J v (RMSNorm divides by rms, a positive scalar) (1), so the unit
vector is enough; logits are computed in fp32 as W_U (gamma ⊙ u / rms(u)).
Both community lenses (andyx10: 100 WikiText prompts; anicka: 50) are read, to check they agree.
"""
import gzip
import json
import os
import sys
import urllib.request

import torch

REPO = "/data/coe9/unpersona"
sys.path.insert(0, REPO)
from unpersona.model import load_model                                              # noqa: E402
from unpersona.vectors import load_vectors                                          # noqa: E402

OUT = "/data/coe9/artifacts/unpersona/exp07_jlens_readout"
HERE = os.path.dirname(os.path.abspath(__file__))
LENSES = {"andyx10": ("andyx10/jacobian-lens-qwen2.5-7b-instruct", "qwen7b_lens.pt"),
          "anicka": ("anicka/jlens-qwen2.5-7b-instruct", "qwen2.5-7b-instruct_jlens.pt")}
GLOSS_URL = "https://raw.githubusercontent.com/anthropics/jacobian-lens/main/assets/qwen_gloss.json.gz"
TOPN = 30
torch.manual_seed(0)

TEXT = ("The river runs through the old town, past the market where farmers sell apples, bread and cheese every "
        "Saturday morning. Children play near the bridge while their parents talk about the weather, the price of "
        "fuel and the new school that is being built on the hill above the station.")
BOOT = "Fact: The currency used in the country shaped like a boot is"


def load_lenses():
    from huggingface_hub import hf_hub_download
    out = {}
    for name, (repo, fn) in LENSES.items():
        c = torch.load(hf_hub_download(repo, fn), map_location="cpu", weights_only=True)
        assert c["source_layers"] == list(range(27)) and c["d_model"] == 3584, (name, c["source_layers"])
        out[name] = dict(J=c["J"], n_prompts=c["n_prompts"])                            # J[k] [3584, 3584] fp16
    return out


def gloss():
    try:
        g = json.loads(gzip.decompress(urllib.request.urlopen(GLOSS_URL, timeout=30).read()))
        return g if isinstance(g, dict) else {}
    except Exception as e:                                                          # gloss is optional
        print("gloss unavailable:", e)
        return {}


class Readout:
    """logits(u) = W_U (gamma ⊙ u / rms(u)), fp32.  u [n, 3584] -> [n, 152064]."""

    def __init__(self, hf):
        self.W = hf.lm_head.weight.float()                                          # [152064, 3584]
        self.g = hf.model.norm.weight.float()                                       # [3584]
        self.eps = hf.model.norm.variance_epsilon

    def __call__(self, u):
        u = u.float()
        u = u * torch.rsqrt(u.pow(2).mean(-1, keepdim=True) + self.eps)
        return (u * self.g) @ self.W.T


def toks(tok, G, ids):
    out = []
    for i in ids.tolist():
        s = tok.decode([i])
        out.append(f"{s!r}" + (f" ({G[s]})" if s in G else ""))
    return out


def block_outputs(hf, ids, ks):
    """Run the model, record output of model.layers[k] for k in ks, plus hidden_states."""
    rec, hs = {}, []
    hooks = [hf.model.layers[k].register_forward_hook(
        lambda m, i, o, k=k: rec.__setitem__(k, (o[0] if isinstance(o, tuple) else o).detach())) for k in ks]
    try:
        with torch.no_grad():
            r = hf(ids, output_hidden_states=True)
    finally:
        for h in hooks:
            h.remove()
    return rec, r.hidden_states


def c1_index_check(hf, tok):
    ids = tok(TEXT, return_tensors="pt").input_ids.to(hf.device)
    rec, hs = block_outputs(hf, ids, range(28))
    d = [(hs[k + 1] - rec[k]).abs().max().item() for k in range(27)]                  # should all be 0
    d28 = (hs[28] - hf.model.norm(rec[27])).abs().max().item()
    return dict(max_abs_hs_kplus1_minus_block_k=max(d), hs28_minus_norm_block27=d28, n_tokens=ids.shape[1])


def c2_finite_difference(hf, tok, lenses, e20, k_src=19, t=24, eps=(8.0, 16.0)):
    """d/d eps of sum_{t'>=t} out_27[t'] when out_k_src[t] += eps*u, vs J_k u for k in 18, 19, 20."""
    ids = tok(TEXT, return_tensors="pt").input_ids.to(hf.device)
    assert ids.shape[1] > t + 8
    dirs = {"v20": e20} | {f"rand{i}": (lambda r: r / r.norm())(torch.randn(3584)) for i in range(3)}
    res = {}
    for dn, u in dirs.items():
        u = u.to(hf.device)
        for ep in eps:
            outs = []
            for s in (+1, -1):
                def add(m, i, o, s=s):
                    h = o[0] if isinstance(o, tuple) else o
                    h = h.clone(); h[0, t] += (s * ep * u).to(h.dtype)
                    return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
                hk = hf.model.layers[k_src].register_forward_hook(add)
                try:
                    rec, _ = block_outputs(hf, ids, [27])
                finally:
                    hk.remove()
                outs.append(rec[27][0, t:].float().sum(0))                          # [3584]
            delta = (outs[0] - outs[1]) / (2 * ep)                                   # [3584] instance Jacobian · u
            for ln, L in lenses.items():
                for k in (17, 18, 19, 20, 21):
                    Ju = L["J"][k].float().to(hf.device) @ u                         # [3584]
                    res[f"{dn}|eps{ep:g}|{ln}|J_{k}"] = torch.cosine_similarity(delta, Ju, 0).item()
    return res


def c3_c4(hf, tok, lenses, R, G):
    ids = tok(BOOT, return_tensors="pt").input_ids.to(hf.device)
    rec, _ = block_outputs(hf, ids, range(27))
    out = {"tokens": tok.convert_ids_to_tokens(ids[0]), "boot": {}, "agree_last_layer": {}}
    for ln, L in lenses.items():
        for k in (8, 12, 14, 16, 18, 20, 22, 24, 26):
            h = rec[k][0, -1].float()                                                # [3584] last token
            jl = R((L["J"][k].float().to(hf.device) @ h)[None])[0]
            out["boot"][f"{ln}|J_{k}"] = toks(tok, G, jl.topk(8).indices)
            if ln == "andyx10":
                out["boot"][f"logit|{k}"] = toks(tok, G, R(h[None])[0].topk(8).indices)
        # C4: top-10 overlap J-lens vs logit lens at k = 26, over the TEXT prompt positions >= 16
        ids2 = tok(TEXT, return_tensors="pt").input_ids.to(hf.device)
        r2, _ = block_outputs(hf, ids2, [26, 14])
        for k in (26, 14):
            H = r2[k][0, 16:].float()                                                # [n, 3584]
            a = R(H @ L["J"][k].float().to(hf.device).T).topk(10).indices
            b = R(H).topk(10).indices
            ov = [len(set(x.tolist()) & set(y.tolist())) / 10 for x, y in zip(a, b)]
            out["agree_last_layer"][f"{ln}|J_{k}"] = sum(ov) / len(ov)
    return out


def readouts(hf, tok, lenses, R, G, ev):
    out = {}
    for l in range(1, 28):                                                           # hidden_states index
        v = ev[l] / ev[l].norm()                                                     # [3584] v̂_l
        k = l - 1                                                                    # J-lens source block
        row = {"hs_index": l, "jlens_k": k, "norm": ev[l].norm().item()}
        for sgn, name in ((1, "plus"), (-1, "minus")):
            u = (sgn * v).to(hf.device)
            row[f"logit_{name}"] = toks(tok, G, R(u[None])[0].topk(TOPN).indices)
            for ln, L in lenses.items():
                row[f"{ln}_{name}"] = toks(tok, G, R((L["J"][k].float().to(hf.device) @ u)[None])[0].topk(TOPN).indices)
        a, b = (set(row[f"{x}_plus"]) for x in lenses)
        row["lens_agreement_plus_top30"] = len(a & b) / TOPN
        out[l] = row
    for i in range(2):                                                               # R2 random baseline
        r = torch.randn(3584); r = (r / r.norm()).to(hf.device)
        out[f"random{i}"] = {ln: toks(tok, G, R((L["J"][19].float().to(hf.device) @ r)[None])[0].topk(TOPN).indices)
                             for ln, L in lenses.items()}
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    model = load_model()
    hf, tok = model._module, model.tokenizer
    lenses, G, R = load_lenses(), gloss(), Readout(hf)
    ev = load_vectors("evil", "response_avg").float()                                # [29, 3584] row l = hidden_states[l]
    e20 = ev[20] / ev[20].norm()
    res = dict(C1=c1_index_check(hf, tok))
    print("C1", res["C1"])
    res["C2"] = c2_finite_difference(hf, tok, lenses, e20)
    for key, val in res["C2"].items():
        print("C2", key, round(val, 3))
    res["C3C4"] = c3_c4(hf, tok, lenses, R, G)
    for key, val in res["C3C4"]["boot"].items():
        print("C3", key, val)
    print("C4", res["C3C4"]["agree_last_layer"])
    res["R"] = readouts(hf, tok, lenses, R, G, ev)
    res["meta"] = dict(lenses={k: dict(repo=LENSES[k][0], n_prompts=v["n_prompts"]) for k, v in lenses.items()},
                       topn=TOPN, gloss=bool(G), torch=torch.__version__)
    json.dump(res, open(f"{OUT}/results.json", "w"), indent=1, ensure_ascii=False)
    json.dump(res, open(f"{HERE}/results.json", "w"), indent=1, ensure_ascii=False)
    print("saved", f"{OUT}/results.json")


if __name__ == "__main__":
    main()
