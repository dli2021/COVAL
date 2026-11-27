# -*- coding: utf-8 -*-
"""Figure 1: engagement-share payout against certified contribution share.

Whiskers are the certified upper end of the ratio-bound interval for the
contribution share, (phi + eps) / (v - eps_v). No group has a certified
positive lower end, so lower whiskers are not drawn. A share is a ratio of two estimated quantities, so the denominator's
uncertainty belongs in the interval.

Reads results/shapley_direct.json (written by shapley_direct.py).
"""
import json, os
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)
BLUE, VERM, INK, MUT = "#0072B2", "#D55E00", "#1a1a1a", "#666666"
mpl.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7.2, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "pdf.fonttype": 42, "ps.fonttype": 42, "figure.dpi": 150,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#444444", "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK})

sd = json.load(open(os.path.join(RES, "shapley_direct.json")))
share = np.array(sd["payout_share"]) * 100        # engagement-share payout
sh = np.array(sd["shapley_share"]) * 100          # contribution share, point estimate
up = np.array(sd["share_upper"]) * 100            # ratio bound, upper
lo = np.array(sd["share_lower"]) * 100            # ratio bound, lower (clipped at 0)
M = len(share)

y = np.arange(M)[::-1]
fig, ax = plt.subplots(figsize=(3.3, 2.25))
h = 0.36
ax.barh(y + h / 2 + 0.02, share, height=h, color=VERM, label="Engagement-share payout")
ax.barh(y - h / 2 - 0.02, sh, height=h, color=BLUE,
        label="Contribution share, certified upper end")
# one-sided: no share has a certified positive lower end, so only the upper
# end of the ratio-bound interval is drawn
ax.errorbar(sh, y - h / 2 - 0.02, xerr=np.vstack([np.zeros_like(sh), up - sh]), fmt="none",
            ecolor=INK, elinewidth=0.7, capsize=1.5)
ax.text(share[-1] + 1.0, y[-1] + h / 2 + 0.02, f"paid {share[-1]:.1f}%", va="center",
        ha="left", fontsize=6.5, color=VERM)
# label below the head's rows, clear of both bars and the whisker
ax.text(sh[-1], y[-1] - h - 0.42, f"contributes {sh[-1]:.1f}%, certified $\\leq${up[-1]:.1f}%",
        va="center", ha="left", fontsize=6.5, color=BLUE)
ax.set_ylim(y[-1] - h - 0.75, y[0] + 0.7)
ax.set_yticks(y, [f"g{i}" + (" (head)" if i == M - 1 else " (tail)" if i == 0 else "")
                  for i in range(M)])
ax.set_xlabel("Share of grand-coalition creator value (%)")
ax.set_xlim(-1, 88)
ax.axvline(0, color=MUT, lw=0.5)
ax.grid(axis="x", alpha=0.25, lw=0.5)
ax.legend(loc="lower center", frameon=False, bbox_to_anchor=(0.45, 1.0), ncol=2,
          handlelength=1.2, columnspacing=1.0)
# Deterministic, metadata-free output: no timestamps or locale in the file.
META = {"pdf": {"Creator": None, "Producer": None, "CreationDate": None},
        "png": {"Software": None}}
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(FIG, f"figure1_pay_vs_contrib.{ext}"),
                bbox_inches="tight", dpi=300 if ext == "png" else None,
                metadata=META[ext])
plt.close(fig)
print("wrote figures/figure1_pay_vs_contrib.{pdf,png}")
print(f"head: paid {share[-1]:.1f}%  contributes {sh[-1]:.1f}%  upper {up[-1]:.1f}%")
