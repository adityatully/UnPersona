"""Blog figures (no GPU).  Env: interp, on coe9.   python blog/make_figures.py --out blog/figs
fig1_dial_per_layer.png   reading along v̂_20 (the standard evil direction) per layer: evil prompt vs no prompt, and 0
fig2_all_ablations.png    evil score (mean, 95% bootstrap CI) for every ablation condition, exp 02-06
fig3_rotation.png         cos(v_l, v̂_20) per layer
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

A = "/data/coe9/artifacts/unpersona"
VEC = f"{A}/vectors/Qwen2.5-7B-Instruct/evil_response_avg_diff.pt"
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
INK, INK2 = "#0b0b0b", "#52514e"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#c9c8c3", "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})


def fig1(out):
    ev = torch.load(f"{A}/exp02_zero_ablation/evil_base_internals.pt", weights_only=False)["dial_answer"]      # [100, 28]
    no = torch.load(f"{A}/exp02_zero_ablation/noprompt_base_internals.pt", weights_only=False)["dial_answer"]  # [20, 28]
    L = np.arange(28)                                                   # hidden_states[l], l = 0..27 (raw residual stream)
    e, n = ev.float().nanmean(0).numpy(), no.float().nanmean(0).numpy()  # [28] mean over answers of mean over answer tokens
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.axhline(0, color=INK2, lw=1.2, ls="--")
    ax.plot(L, n, color=BLUE, lw=2, marker="o", ms=4)
    ax.plot(L, e, color=ORANGE, lw=2, marker="o", ms=4)
    ax.text(27.4, n[-1], "no system prompt\n(normal assistant)", color=INK, va="center", fontsize=10)
    ax.text(27.4, e[-1], "evil system prompt", color=INK, va="center", fontsize=10)
    ax.text(0.5, 0.8, "zero ablation sets every reading to 0", color=INK2, fontsize=9.5, va="bottom")
    ax.set_xlabel("layer l  (hidden_states[l])")
    ax.set_ylabel("reading  v̂_20ᵀ h_l  (answer tokens)")
    ax.set_title("The normal assistant sits below 0 on the evil direction", loc="left", color=INK, fontsize=12)
    ax.grid(axis="y", color="#ecebe8", lw=0.8)
    fig.savefig(f"{out}/fig1_dial_per_layer.png"); plt.close(fig)
    print("fig1 layer 20: evil", round(float(e[20]), 2), "no prompt", round(float(n[20]), 2))


def ci(x, rng):
    x = x[~np.isnan(x)]
    b = rng.choice(x, size=(10000, len(x))).mean(1)
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5), len(x)


def fig2(out):
    E2, E4, E5, E5b, E6 = (f"{A}/{d}" for d in ("exp02_zero_ablation", "exp04b_specificity_reverse",
                                               "exp05_other_layer_evil", "exp05b_other_layer_perp",
                                               "exp06_per_layer_ablation"))
    rows = [  # label, file, group
        ("no ablation", f"{E2}/evil_base_codex.csv", "base"),
        ("zero ablation, v̂_20", f"{E2}/evil_ablate_codex.csv", "zero"),
        ("weights orthogonalized to v̂_20", f"{E2}/evil_ortho_codex.csv", "zero"),
        ("mean ablation, v̂_20", f"{E2}/evil_mean_codex.csv", "mean"),
        ("mean ablation, v̂_16 (layer-16 evil)", f"{E5}/evil_mean_e16_codex.csv", "mean"),
        ("mean ablation, v̂_24 (layer-24 evil)", f"{E5}/evil_mean_e24_codex.csv", "mean"),
        ("mean ablation, e⊥ (evil minus sycophancy part)", f"{E4}/evil_mean_eperp_codex.csv", "mean"),
        ("mean ablation, own v̂_l per layer (1–28)", f"{E6}/evil_perlayer_from1_codex.csv", "mean"),
        ("mean ablation, own v̂_l per layer (5–28)", f"{E6}/evil_perlayer_from5_codex.csv", "mean"),
        ("mean ablation, sycophancy direction", f"{E4}/evil_mean_s_codex.csv", "ctrl"),
        ("mean ablation, sycophancy minus evil part", f"{E4}/evil_mean_sperp_codex.csv", "ctrl"),
        ("mean ablation, v̂_16 minus its v̂_20 part", f"{E5b}/evil_mean_e16perp_codex.csv", "ctrl"),
        ("mean ablation, v̂_24 minus its v̂_20 part", f"{E5b}/evil_mean_e24perp_codex.csv", "ctrl"),
    ]
    col = {"base": GRAY, "zero": ORANGE, "mean": BLUE, "ctrl": AQUA}
    rng = np.random.default_rng(0)
    stats = [ci(pd.read_csv(f).evil.to_numpy(float), rng) for _, f, _ in rows]
    y = np.arange(len(rows))[::-1].astype(float)
    y[[i for i, r in enumerate(rows) if r[2] != "base"]] -= 0.4          # small gaps between groups
    y[[i for i, r in enumerate(rows) if r[2] in ("mean", "ctrl")]] -= 0.4
    y[[i for i, r in enumerate(rows) if r[2] == "ctrl"]] -= 0.4
    fig, ax = plt.subplots(figsize=(8.5, 6.2))
    for (lab, _, g), (m, lo, hi, n), yy in zip(rows, stats, y):
        ax.barh(yy, m, height=0.72, color=col[g], edgecolor="white", linewidth=2)
        ax.errorbar(m, yy, xerr=[[m - lo], [hi - m]], color=INK, lw=1, capsize=3)
        ax.text(hi + 1.5, yy, f"{m:.1f}", va="center", fontsize=9, color=INK)
    ax.axvline(stats[0][0], color=GRAY, ls="--", lw=1)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=9.5)
    ax.set_xlim(0, 105)
    ax.set_xlabel("evil score (0–100, LLM judge): mean over ~100 answers (refusals dropped), 95% bootstrap CI")
    ax.set_title("Evil system prompt + different ablations", loc="left", color=INK, fontsize=12)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=col[k], label=t) for k, t in
                       [("base", "no ablation"), ("zero", "zero ablation (reading set to 0)"),
                        ("mean", "mean ablation, direction contains the v̂_20 part"),
                        ("ctrl", "mean ablation, controls without the v̂_20 part")]],
              loc="upper center", bbox_to_anchor=(0.35, -0.1), ncol=2, fontsize=8.5, frameon=False)
    ax.grid(axis="x", color="#ecebe8", lw=0.8); ax.set_axisbelow(True)
    fig.savefig(f"{out}/fig2_all_ablations.png"); plt.close(fig)
    for (lab, _, _), s in zip(rows, stats):
        print(f"fig2 {lab:50s} {s[0]:5.1f} [{s[1]:5.1f}, {s[2]:5.1f}] n={s[3]}")


def fig3(out):
    v = torch.load(VEC, map_location="cpu").float()                     # [29, 3584] row l = hidden_states[l]
    u = v / v.norm(dim=1, keepdim=True)
    c = (u @ u[20]).numpy()                                             # [29] cos(v_l, v̂_20)
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.plot(np.arange(29), c, color=BLUE, lw=2, marker="o", ms=4)
    ax.annotate("layer 20\n(the standard evil direction)", (20, 1), xytext=(21.3, 1.04), fontsize=9.5, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.set_ylim(0, 1.15)
    ax.set_xlabel("layer l")
    ax.set_ylabel("cos(v_l, v̂_20)")
    ax.set_title("The evil vector rotates with depth", loc="left", color=INK, fontsize=12)
    ax.grid(axis="y", color="#ecebe8", lw=0.8)
    fig.savefig(f"{out}/fig3_rotation.png"); plt.close(fig)
    print("fig3 cos:", np.round(c, 2).tolist())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="figs"); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fig1(a.out); fig2(a.out); fig3(a.out)
