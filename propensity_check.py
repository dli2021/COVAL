# -*- coding: utf-8 -*-
"""
Methodologist's question: is p_0(g) a KNOWN design constant or something we
estimated from the evaluation data?

KuaiRand inserts a video drawn uniformly from a fixed pool, so the design
propensity of group g is |pool_g| / |pool|. We compare that design constant
with the empirical group share used in the estimator, and check that every row
of the random log is actually flagged as a random exposure.
"""
import os, json
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "KuaiRand-Pure", "data")

vid = pd.read_csv(f"{DATA}/video_features_basic_pure.csv", usecols=["video_id", "author_id"])
groups = pd.read_csv(os.path.join(HERE, "author_groups.csv")).set_index("author_id")["group"]
rand = pd.read_csv(f"{DATA}/log_random_4_22_to_5_08_pure.csv",
                   usecols=["user_id", "video_id", "is_rand", "is_click"])

print("rows in random log:", len(rand))
print("is_rand == 1 fraction:", rand.is_rand.mean())
print("distinct videos in random log:", rand.video_id.nunique())
print("rows in video table:", len(vid))

rand = rand.merge(vid, on="video_id", how="left")
rand["g"] = rand["author_id"].astype("int64").map(groups).astype(int)

# design propensity: composition of the pool actually used for random insertion
pool = rand[["video_id", "author_id"]].drop_duplicates()
pool["g"] = pool["author_id"].astype("int64").map(groups).astype(int)
design = pool.groupby("g").size() / len(pool)
empirical = rand["g"].value_counts(normalize=True).sort_index()

cmp = pd.DataFrame({"pool_videos": pool.groupby("g").size(),
                    "design_p0": design, "empirical_p0": empirical})
cmp["rel_diff_%"] = 100 * (cmp.empirical_p0 - cmp.design_p0) / cmp.design_p0
print("\n", cmp.to_string(float_format=lambda x: f"{x:.5f}"))
print(f"\nmax |relative difference| = {cmp['rel_diff_%'].abs().max():.2f}%")
print(f"W from design = {1/design.min():.2f}, W from empirical = {1/empirical.min():.2f}")

# per-user check: does every user see the same pool? (design constancy across x)
per_user_pool = rand.groupby("user_id")["video_id"].nunique()
print(f"\nvideos seen per user in random slice: median {per_user_pool.median():.0f}, "
      f"min {per_user_pool.min()}, max {per_user_pool.max()}")
# does group composition of random exposures vary by user activity? (should not, by design)
act = rand.groupby("user_id").size()
hi = rand[rand.user_id.isin(act[act > act.median()].index)]["g"].value_counts(normalize=True).sort_index()
lo = rand[rand.user_id.isin(act[act <= act.median()].index)]["g"].value_counts(normalize=True).sort_index()
print("max |share difference| between heavy and light users:",
      round(float((hi - lo).abs().max()), 5))

hl = float((hi - lo).abs().max())
mx = float(cmp["rel_diff_%"].abs().max())
json.dump({"max_share_diff_heavy_vs_light_users": round(hl, 5),
           "max_rel_diff_vs_pool_composition_pct": round(mx, 2),
           "W_from_design": round(float(1 / design.min()), 2),
           "W_from_empirical": round(float(1 / empirical.min()), 2),
           "n_random_rows": int(len(rand)),
           "distinct_videos_random_slice": int(rand.video_id.nunique())},
          open(os.path.join(HERE, "results", "propensity_check.json"), "w"), indent=1)
print("wrote results/propensity_check.json")
