# -*- coding: utf-8 -*-
"""Figure 2: (a) resolution versus granularity on KuaiRand (results/granularity.json);
(b) resolution versus randomized traffic (results/lean_frontier.csv);
(c) semi-synthetic ground truth at M = 8, one replicate (results/synthetic_M8_rep0.npz)."""
import json, os
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results"); FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)
BLUE, VERM, GREEN, GREY, INK = "#0072B2", "#D55E00", "#009E73", "#9a9a9a", "#1a1a1a"
mpl.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7, "axes.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#444444"})

G = json.load(open(os.path.join(RES, "granularity.json")))
Ms = sorted(int(k) for k in G)
dec = [100 * G[str(m)]["paired_decisive_frac"] for m in Ms]
blk = [100 * G[str(m)]["paired_blocked_frac"] for m in Ms]
over = [G[str(m)]["head_overpaid"] for m in Ms]

fig, (a, f, b) = plt.subplots(1, 3, figsize=(7.1, 2.25), gridspec_kw=dict(wspace=0.42))
a.plot(Ms, dec, "-o", color=BLUE, ms=4.5, lw=1.2, label="decisive")
a.plot(Ms, blk, "--s", color=VERM, ms=4.5, lw=1.2, label="blocked")
for m, o, d in zip(Ms, over, dec):
    if o:
        a.plot(m, d, marker="*", color=GREEN, ms=9, ls="none", zorder=5)
a.plot([], [], marker="*", color=GREEN, ms=8, ls="none", label="head overpaid")
a.set_xticks(Ms); a.set_xlabel("number of creator groups $M$")
a.set_ylabel("coalitions (%)"); a.set_ylim(0, 105); a.set_xlim(Ms[0] - 0.7, Ms[-1] + 0.7)
a.grid(alpha=0.25, lw=0.5)
a.legend(loc="upper right", bbox_to_anchor=(1.03, 1.03), frameon=False, fontsize=6.5, handlelength=1.6)
a.set_title("(a) resolution vs. groups", fontsize=8, loc="left")

fr = pd.read_csv(os.path.join(RES, "lean_frontier.csv"))
u = fr[fr.axis == "users"].sort_values("impressions")
c = fr[fr.axis == "impressions_per_user"].sort_values("impressions")
f.plot(u.impressions / 1e3, u.paired_blocked, "-o", color=BLUE, ms=4.5, lw=1.2,
       label="fewer users")
f.plot(c.impressions / 1e3, c.paired_blocked, "--D", color=VERM, ms=4, lw=1.2,
       label="capped impr./user")
f.set_xscale("log"); f.set_xlabel("randomized impressions (thousands)")
f.set_ylabel("certified blocked coalitions"); f.set_ylim(-4, 110)
f.grid(alpha=0.25, lw=0.5, which="both")
f.legend(loc="center left", bbox_to_anchor=(0.02, 0.42), frameon=False, fontsize=6.5, handlelength=1.6)
f.set_xticks([100, 300, 1000], ["100", "300", "1000"]); f.minorticks_off()
f.set_title("(b) resolution vs. traffic", fontsize=8, loc="left")

z = np.load(os.path.join(RES, "synthetic_M8_rep0.npz"), allow_pickle=True)
vC, eC, vs, st = z["Dh"][0][1:], z["eD"][0][1:], z["xstar"][0][1:], z["state"]
for lab, col, mk, sel in [("undecidable", GREY, "o", st == "undecidable"),
                          ("stable", BLUE, "^", st == "stable"),
                          ("blocked", VERM, "s", st == "BLOCKED")]:
    b.errorbar(vs[sel], vC[sel], yerr=eC[sel], fmt=mk, ms=2.6, color=col, ecolor=col,
               elinewidth=0.4, alpha=0.8, label=lab)
lo = min(vs.min(), (vC - eC).min()) * 1.05; hi = max(vs.max(), (vC + eC).max()) * 1.05
b.plot([lo, hi], [lo, hi], "--", color=INK, lw=0.7)
b.axhline(0, color=INK, lw=0.4, alpha=0.6); b.axvline(0, color=INK, lw=0.4, alpha=0.6)
b.set_xlim(vs.min() * 1.08, vs.max() * 1.08); b.set_ylim(lo, hi)
b.set_xlabel(r"true excess $v^*(C) - \theta^*(C)$"); b.set_ylabel(r"paired estimate $\pm$ certificate")
b.grid(alpha=0.25, lw=0.5)
b.legend(loc="lower right", bbox_to_anchor=(1.04, -0.02), frameon=False, fontsize=6.5, handletextpad=0.3)
b.set_title("(c) ground truth, $M=8$", fontsize=8, loc="left")

META = {"pdf": {"Creator": None, "Producer": None, "CreationDate": None}, "png": {"Software": None}}
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(FIG, f"figure2_validation.{ext}"), bbox_inches="tight",
                dpi=300 if ext == "png" else None, metadata=META[ext])
print("wrote figures/figure2_validation", Ms, dec, blk, over,
      "covered", int((np.abs(vC - vs) <= eC).sum()), "/", len(vs))
