# -*- coding: utf-8 -*-
"""Rebuild the two control groupings from the shipped exposure grouping.

`author_groups.csv` (shipped) is the exposure grouping used in the paper: the
6,510 authors ranked by their production-log impression count and split into
M=8 equal-count octiles, fixed before any outcome was examined. It is shipped
rather than recomputed because ties at the octile boundaries (authors with
identical impression counts) are broken by the original ordering; recomputing
the ranking from scratch reassigns a handful of boundary authors and would
shift the audited numbers slightly.

This script derives the two controls from it, deterministically:

  author_groups_placebo.csv  negative control. The group label is permuted
                             across authors with a fixed seed, preserving the
                             eight group sizes exactly and destroying the
                             association between group identity and exposure.
  author_groups_quality.csv  positive control. Octiles by smoothed
                             click-through rate on the randomized slice, so the
                             top group is the one that genuinely performs best.

Run once before the audit scripts. Reproduces both control files byte for byte.
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "KuaiRand-Pure", "data")
M, SEED, PRIOR_N = 8, 20260819, 20


def main():
    base = pd.read_csv(os.path.join(HERE, "author_groups.csv"))

    # --- negative control: permute labels, keep group sizes ---
    rng = np.random.default_rng(SEED)
    pl = base.copy()
    pl["group"] = rng.permutation(base["group"].to_numpy())
    pl.to_csv(os.path.join(HERE, "author_groups_placebo.csv"), index=False)

    # --- positive control: octiles by smoothed randomized-slice CTR ---
    vid = pd.read_csv(f"{DATA}/video_features_basic_pure.csv",
                      usecols=["video_id", "author_id"])
    rnd = pd.read_csv(f"{DATA}/log_random_4_22_to_5_08_pure.csv",
                      usecols=["video_id", "is_click"])
    df = rnd.merge(vid, on="video_id", how="inner")
    agg = df.groupby("author_id")["is_click"].agg(["sum", "count"])
    mu = agg["sum"].sum() / agg["count"].sum()
    agg["ctr"] = (agg["sum"] + PRIOR_N * mu) / (agg["count"] + PRIOR_N)
    ctr = agg.reindex(base["author_id"])["ctr"].fillna(mu).to_numpy()

    order = np.argsort(ctr)
    g = np.empty(len(order), dtype=int)
    for q in range(M):
        g[order[q * len(order) // M:(q + 1) * len(order) // M]] = q
    ql = base.copy()
    ql["group"] = g
    ql.to_csv(os.path.join(HERE, "author_groups_quality.csv"), index=False)

    print(f"authors: {len(base)}")
    print("group sizes:", base.group.value_counts().sort_index().tolist())
    print("placebo agreement with exposure grouping: "
          f"{(pl.group.to_numpy() == base.group.to_numpy()).mean():.4f}")
    print("quality agreement with exposure grouping: "
          f"{(ql.group.to_numpy() == base.group.to_numpy()).mean():.4f}")
    print("mean smoothed CTR by quality octile:",
          [round(float(ctr[g == q].mean()), 4) for q in range(M)])


if __name__ == "__main__":
    main()
