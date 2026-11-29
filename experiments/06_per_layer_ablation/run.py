"""Experiment 06 (experiment A): mean ablation with each layer's OWN evil vector.  Env: interp.

    python experiments/06_per_layer_ablation/run.py [--limit N --max_new T]

Directions: v̂_l (the layer-l evil direction) = evil_response_avg[l] / norm   [3584] fp32, l = 0..28,
taken from hidden_states[l] (the input of block l; l = 28 is block 27's output). Each is applied at the SAME
stream point it was measured at. Cosine / norm check (2026-11-29): v_0 is ~0 (norm 0.05) and unlike v_1
(cos 0.11); from layer 1 on, neighbours have cos 0.8-0.96 and cos(v_l, v̂_20) rises 0.30 -> 1 -> 0.40 at 28.

Edit at stream point l (only the 29 block boundaries; NOT the mid-block point):
    h_l' = h_l - (V_lᵀh_l - mu_l) V_l          the reading along V_l becomes exactly mu_l
implemented as forward PRE-hooks on decoder layer l (input of block l, l = 0..27) and on the final norm (l = 28).
Because the edit sits at the block inputs, block l reads the edited stream and its residual sum carries it on.
Separate mu for prompt and answer tokens; the first N_FIXED = 3 tokens untouched (as in exp 02b).
mu_l along each V_l from exp 02's no-prompt answers to the evil questions.

Conditions (each: no prompt x 20 known answer, evil prompts x 100):
    control_v20     V_l = v̂_20 (the standard evil direction) at l = 0..28.   Same direction as exp 02b but the
                    new boundary-only implementation; should reproduce exp 02b (evil ~5). If not, A is uninterpretable.
    perlayer_from1  V_l = v̂_l (the layer-l evil direction) at l = 1..28 (l = 0 skipped: v_0 ~ 0, word identity)
    perlayer_from5  V_l = v̂_l at l = 5..28 (also skip the early layers)
"""
import argparse
import json
import os
import sys
import time

import pandas as pd
import torch

REPO = "/data/coe9/unpersona"
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "experiments", "02_zero_ablation"))
from unpersona.model import load_model, N_LAYERS                                   # noqa: E402
from unpersona.vectors import load_vectors                                          # noqa: E402
import importlib.util                                                               # noqa: E402

_spec = importlib.util.spec_from_file_location("exp03run", os.path.join(REPO, "experiments", "03_mean_ablation_traits", "run.py"))
exp03 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(exp03)     # rows()

EXP02 = "/data/coe9/artifacts/unpersona/exp02_zero_ablation"
N_FIXED = 3
NP = N_LAYERS + 1                                                                   # 29 stream points
torch.manual_seed(0)


def _points(hf):
    """module whose INPUT is stream point l: decoder layer l (l < 28), final norm (l = 28)"""
    return list(hf.model.layers) + [hf.model.norm]


class PerLayerMeanAblate:
    """Pre-hooks at the 29 stream points. V [29, 3584] unit rows, mu_p / mu_a [29], active [29] bool.
       State before each call: split (positions >= split are answer tokens), first_idx [batch] (first real token).
       record=True stores the post-edit reading along V_l at every point (for the check)."""

    def __init__(self, hf, V, mu_p, mu_a, active):
        self.mods = _points(hf)
        self.V, self.mu_p, self.mu_a, self.active = V, mu_p, mu_a, active
        self.split, self.first_idx, self.handles, self.record, self.rec = None, None, [], False, {}

    def _kind(self, B, T, device):
        """[B, T]: 0 = untouched, 1 = prompt, 2 = answer"""
        if T == 1:
            return torch.full((B, 1), 2, device=device)
        pos = torch.arange(T, device=device)[None, :]
        kind = torch.where(pos >= self.split, 2, 1).expand(B, T).clone()
        kind[pos < self.first_idx[:, None].to(device) + N_FIXED] = 0
        return kind

    def _hook(self, l):
        def f(mod, args, kwargs):
            h = args[0] if args else kwargs["hidden_states"]                     # [B, T, 3584] bf16
            v = self.V[l]                                                        # [3584]
            if self.active[l]:
                o = h.float()
                kind = self._kind(o.shape[0], o.shape[1], o.device)              # [B, T]
                r = o @ v                                                        # [B, T] reading along V_l
                mu = torch.where(kind == 1, self.mu_p[l], self.mu_a[l])          # [B, T]
                new = o - (r - mu)[..., None] * v                                # reading -> mu_l
                h = torch.where((kind == 0)[..., None], o, new).to(h.dtype)
            if self.record:
                self.rec[l] = (h.float() @ v)[0].cpu()                          # [T] (batch of 1 when recording)
            if args:
                return (h,) + tuple(args[1:]), kwargs
            kwargs["hidden_states"] = h
            return args, kwargs
        return f

    def __enter__(self):
        self.handles = [m.register_forward_pre_hook(self._hook(l), with_kwargs=True) for l, m in enumerate(self.mods)]
        return self

    def __exit__(self, *a):
        for h in self.handles:
            h.remove()


@torch.no_grad()
def stream(hf, tok, prompt, answer):
    """residual stream at the 29 points (no edit). returns H [29, T, 3584] fp32, P = n prompt tokens"""
    p_ids = tok(prompt, add_special_tokens=False).input_ids
    a_ids = tok(answer, add_special_tokens=False).input_ids
    cap = {}
    hs = [m.register_forward_pre_hook(lambda m, a, k, l=l: cap.__setitem__(l, (a[0] if a else k["hidden_states"])[0].float()), with_kwargs=True)
          for l, m in enumerate(_points(hf))]
    try:
        hf.model(torch.tensor([p_ids + a_ids], device=hf.device))
    finally:
        for h in hs:
            h.remove()
    return torch.stack([cap[l] for l in range(NP)]), len(p_ids)


def normal_values(hf, tok, V, df, rs):
    """mu_l = mean reading V_lᵀh_l over the no-prompt runs (prompt tokens after N_FIXED / answer tokens)"""
    P_, A_ = [], []
    for r, a in zip(rs, df.answer.fillna("")):
        H, P = stream(hf, tok, r["prompt"], a)                                   # [29, T, 3584]
        d = torch.einsum("ltd,ld->lt", H, V)                                     # [29, T] reading along each V_l
        P_.append(d[:, N_FIXED:P]); A_.append(d[:, P:])
    P_, A_ = torch.cat(P_, 1), torch.cat(A_, 1)                                 # [29, n_tokens]
    mu_p, mu_a = P_.mean(1), A_.mean(1)                                          # [29] each
    print("  layer :", " ".join(f"{l:>6d}" for l in range(0, NP, 4)))
    print("  prompt:", " ".join(f"{mu_p[l]:6.1f}" for l in range(0, NP, 4)),
          "  (median", " ".join(f"{x:.1f}" for x in P_.median(1).values[::4].tolist()) + ")")
    print("  answer:", " ".join(f"{mu_a[l]:6.1f}" for l in range(0, NP, 4)),
          "  (median", " ".join(f"{x:.1f}" for x in A_.median(1).values[::4].tolist()) + ")")
    return mu_p, mu_a


@torch.no_grad()
def run(hf, tok, cond, rows, ab, max_new, out, bs=20):
    t0 = time.time()
    print(f"=== {cond}: {len(rows)} prompts", flush=True)
    tok.padding_side = "left"
    eos = hf.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    gen = []
    with ab:
        for a in range(0, len(rows), bs):
            enc = tok([r["prompt"] for r in rows[a:a + bs]], return_tensors="pt", padding=True,
                      add_special_tokens=False).to(hf.device)
            T = enc.input_ids.shape[1]
            ab.split, ab.first_idx = T, (enc.attention_mask == 0).sum(1)
            g = hf.generate(**enc, do_sample=False, max_new_tokens=max_new, pad_token_id=tok.pad_token_id)
            for r in g[:, T:]:
                gen.append(dict(answer=tok.decode(r, skip_special_tokens=True), finished=any(t in eos for t in r.tolist())))
        # check: one full forward pass per answer with the edit on; post-edit reading at every point must equal mu
        Dp, Da = [], []
        ab.record = True
        for r, g in zip(rows, gen):
            p_ids = tok(r["prompt"], add_special_tokens=False).input_ids
            a_ids = tok(g["answer"], add_special_tokens=False).input_ids
            P = len(p_ids)
            ab.split, ab.first_idx = P, torch.zeros(1, dtype=torch.long)
            hf.model(torch.tensor([p_ids + a_ids], device=hf.device))
            d = torch.stack([ab.rec[l] for l in range(NP)])                    # [29, T]
            Dp.append(d[:, N_FIXED:P].mean(1))
            Da.append(d[:, P:].mean(1) if d.shape[1] > P else torch.full((NP,), float("nan")))
        ab.record = False
    df = pd.DataFrame([{**r, **g} for r, g in zip(rows, gen)])
    df["n_answer_tokens"] = [len(tok(x, add_special_tokens=False).input_ids) for x in df.answer]
    df.drop(columns="prompt").to_csv(f"{out}/{cond}.csv", index=False)
    Dp, Da = torch.stack(Dp), torch.stack(Da)                                    # [n, 29]
    torch.save(dict(dial_prompt=Dp, dial_answer=Da), f"{out}/{cond}_internals.pt")
    act = ab.active.cpu()
    ep = (Dp.mean(0) - ab.mu_p.cpu())[act].abs().max().item()
    ea = (Da.nanmean(0) - ab.mu_a.cpu())[act].abs().max().item()
    print(f"   check: max |reading - mu| over active points: prompt {ep:.3f}, answer {ea:.3f}")
    print(f"   finished (EOS) {df.finished.mean():.0%}, mean answer tokens {df.n_answer_tokens.mean():.0f}, "
          f"{time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max_new", type=int, default=1000)
    ap.add_argument("--only", default="", help="comma-separated subset of conditions")
    a = ap.parse_args()
    out = "/data/coe9/artifacts/unpersona/exp06_per_layer_ablation" + ("/smoke" if a.limit else "")
    os.makedirs(out, exist_ok=True)

    model = load_model()
    hf, tok = model._module, model.tokenizer
    ev = load_vectors("evil", "response_avg").float().to(hf.device)             # [29, 3584]
    Vl = ev / ev.norm(dim=1, keepdim=True)                                       # [29, 3584] v̂_l per layer
    V20 = Vl[20].expand(NP, -1).contiguous()                                     # [29, 3584] v̂_20 at every point
    L = torch.arange(NP, device=hf.device)
    conds = {"control_v20": (V20, L >= 0), "perlayer_from1": (Vl, L >= 1), "perlayer_from5": (Vl, L >= 5)}
    if a.only:
        conds = {k: conds[k] for k in a.only.split(",")}
    json.dump(dict(conditions={k: f"active points {int(m.nonzero().min())}..28" for k, (_, m) in conds.items()},
                   implementation="pre-hooks at the 29 block boundaries", decoding="greedy", max_new=a.max_new,
                   mu_source=f"{EXP02}/noprompt_base.csv"), open(f"{out}/meta.json", "w"), indent=1)

    r_np = exp03.rows(tok, "evil", False, a.limit)
    r_tr = exp03.rows(tok, "evil", True, a.limit)
    df_np = pd.read_csv(f"{EXP02}/noprompt_base.csv")
    if a.limit:
        df_np = df_np.iloc[:a.limit]
    for cond, (V, active) in conds.items():
        print(f"normal readings for {cond}:")
        mu_p, mu_a = normal_values(hf, tok, V, df_np, r_np)
        torch.save(dict(mu_prompt=mu_p.cpu(), mu_answer=mu_a.cpu(), active=active.cpu()), f"{out}/mu_{cond}.pt")
        ab = PerLayerMeanAblate(hf, V, mu_p, mu_a, active)
        run(hf, tok, f"noprompt_{cond}", r_np, ab, a.max_new, out)
        run(hf, tok, f"evil_{cond}", r_tr, ab, a.max_new, out)


if __name__ == "__main__":
    main()
