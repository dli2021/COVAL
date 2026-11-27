# -*- coding: utf-8 -*-
"""Negative control over many permutations.

The shipped placebo (make_groups.py) is one permutation. This script repeats
it with 20 further seeds, each a full default audit on permuted group labels
(group sizes preserved), and reports the distribution of certified blocked
coalitions and monotonicity failures. Each run is a diagnostic at its own
per-configuration level delta/R; none of its verdicts is a finding.

Usage: python placebo_seeds.py [n_seeds]
"""
import json, os, subprocess, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
TMP = os.path.join(OUT, "placebo_seeds")


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    os.makedirs(TMP, exist_ok=True)
    base = pd.read_csv(os.path.join(HERE, "author_groups.csv"))
    rows = []
    for s in range(1, n + 1):
        pl = base.copy()
        pl["group"] = np.random.default_rng(1000 + s).permutation(base["group"].to_numpy())
        gfile = os.path.join(TMP, f"groups_s{s}.csv")
        pl.to_csv(gfile, index=False)
        tag = f"placebo_s{s}"
        env = dict(os.environ, GROUPS_CSV=gfile, NFAM=os.environ.get("NFAM", "40"))
        subprocess.run([sys.executable, "lean_audit.py", tag, "0.02", "coalition_mean", "is_click"],
                       cwd=HERE, env=env, check=True, stdout=subprocess.DEVNULL)
        d = json.load(open(os.path.join(OUT, f"leanaudit_{tag}.json")))
        rows.append(dict(seed=1000 + s, blocked=d["engagement_share"]["blocked"],
                         paired_blocked=d["engagement_share_paired"]["blocked"],
                         theory_blocked=d["uM_grand_paired"]["blocked"],
                         mono=d["monotonicity"]["violations"],
                         head_paid=d["payout_share"][-1] if "payout_share" in d else None))
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "placebo_seeds.csv"), index=False)
    summ = dict(n=n, blocked_min=int(df.blocked.min()), blocked_median=float(df.blocked.median()),
                blocked_max=int(df.blocked.max()), mono_max=int(df.mono.max()),
                paired_blocked_min=int(df.paired_blocked.min()),
                paired_blocked_median=float(df.paired_blocked.median()),
                paired_blocked_max=int(df.paired_blocked.max()),
                runs_with_mono_failure=int((df.mono > 0).sum()))
    json.dump(summ, open(os.path.join(OUT, "placebo_seeds.json"), "w"), indent=1)
    print(summ)


if __name__ == "__main__":
    main()
