# COVAL: certified auditing of creator data-sharing games from logged feedback

Code and result data for every number, table and figure in the paper.

Everything reported in the paper is produced by the scripts here; no number is
hand-entered. The `results/` directory contains the exact outputs the paper was
written from, so you can check every claim without re-running anything. If you
do re-run, the scripts overwrite those files and you can diff them.

---

## 1. Environment

```
python >= 3.10
pip install -r requirements.txt
```

Everything is CPU-only. The full grid in section 4 takes about 35 minutes on a
laptop CPU; the long jobs in section 5 are listed separately.

## 2. Getting the data

Two public datasets are needed. Neither is redistributed here. Download them and
extract into `data/` so the paths below exist exactly as shown.

### KuaiRand-Pure (primary dataset, ~47 MB)

Short-video logs with a randomised-exposure slice. Released under CC BY-SA 4.0.

- Landing page: <https://kuairand.com/>
- Direct archive: <https://zenodo.org/records/10439422/files/KuaiRand-Pure.tar.gz>

```
tar -xzf KuaiRand-Pure.tar.gz -C data/
```

must yield

```
data/KuaiRand-Pure/data/log_standard_4_08_to_4_21_pure.csv
data/KuaiRand-Pure/data/log_standard_4_22_to_5_08_pure.csv
data/KuaiRand-Pure/data/log_random_4_22_to_5_08_pure.csv
data/KuaiRand-Pure/data/video_features_basic_pure.csv
data/KuaiRand-Pure/data/user_features_pure.csv
```

### Open Bandit Dataset (second platform, ~394 MB)

Fashion e-commerce logs under a uniform-random and a Bernoulli Thompson policy.

- Landing page: <https://research.zozo.com/data.html>
- Repository: <https://github.com/st-tech/zr-obp>

Extract so that

```
data/obd_full/open_bandit_dataset/random/{all,men,women}/*.csv
data/obd_full/open_bandit_dataset/bts/{all,men,women}/*.csv
```

exist. Only the `all`, `men` and `women` campaigns are used.

## 3. The one setting you must not vary mid-run

`NFAM` (the paper's R) prices the union bound over every reported configuration
rather than one. Each configuration (training map, serving temperature,
deviation prior, reward, grouping, sampling contract, number of groups) defines
a different characteristic function and therefore its own family of estimands.
The paper reports exactly 40 KuaiRand configurations, listed one per line in
`configurations.csv` (10 specifications, 4 further granularities, 6 traffic
subsamples, 20 placebo permutations), and prices `NFAM=40`, so each
configuration receives error budget delta/40. At M = 8 a configuration has
3,360 family members (Table 2 of the paper; `contract.percfg`) and
L = ln(4 * 2 * 40 * 3360 / 0.05) = 16.88. `granularity.py` and `synthetic.py`
use the same rule with each M's own family size. The `NFAM=1` run `r1` is not
one of the 40: it shows what pricing a single configuration would give, and the
paper reports it only as that comparison. Likewise the `R100` to `R1000` runs
price more configurations than were reported; they show how the verdicts depend
on R. `balancedness.py` is a test added after review at the family's
per-statement level; its four extra statements raise the total error level by
less than 1e-6.

**Every command below must be run with the same `NFAM`, or the certificates are
not simultaneous and the numbers will not match the paper.**

```
export NFAM=40          # Windows: set NFAM=40
```

## 4. Reproducing the paper

```bash
export NFAM=40
python make_groups.py                                          # control groupings
python propensity_check.py                                     # randomization check (Sec 5.1)

# main audit and the specification surface
python lean_audit.py  main   0.02 coalition_mean is_click      # default
python lean_audit.py  b001   0.01 coalition_mean is_click      # concentrated
python lean_audit.py  b005   0.05 coalition_mean is_click      # dispersed
python lean_audit.py  gmean  0.02 global_mean    is_click      # conservative prior
python lean_audit.py  lview  0.02 coalition_mean long_view     # dwell reward
python lean_audit.py  imp    0.02 coalition_mean is_click --imp   # impression contract
NFAM=1 python lean_audit.py r1 0.02 coalition_mean is_click    # cost of honest pricing
GROUPS_CSV=author_groups_placebo.csv \
  python lean_audit.py placebo 0.02 coalition_mean is_click    # negative control
GROUPS_CSV=author_groups_quality.csv \
  python lean_audit.py quality 0.02 coalition_mean is_click    # positive control
python lean_pooled.py pooled       0.02 coalition_mean is_click   # pooled map
python lean_pooled.py pooled_gmean 0.02 global_mean    is_click

# direct Shapley certificates, controls, baselines
python shapley_direct.py                                       # default
python shapley_direct.py _b001    0.01 coalition_mean is_click
python shapley_direct.py _b005    0.05 coalition_mean is_click
python shapley_direct.py _gmean   0.02 global_mean    is_click
python shapley_direct.py _lview   0.02 coalition_mean long_view
GROUPS_CSV=author_groups_placebo.csv python shapley_direct.py _placebo
GROUPS_CSV=author_groups_quality.csv python shapley_direct.py _quality
python placebo_seeds.py 20                                     # 20 more permutations
python complementarity.py                                      # pooling helps prediction
python lean_extra.py frontier                                  # traffic frontier
python rq6_baselines.py                                        # Table 6, loss-utility rows
python lean_rq6.py                                             # Table 6, all rows
python tau_beta.py                                             # volume-value correlation

# semi-synthetic ground truth and granularity
python synthetic.py 4 100
python synthetic.py 8 100
SYN_REP0_ONLY=1 python synthetic.py 8 1                        # replicate shown in Figure 2c
python granularity.py 4 6 8 12                                 # M = 16: see section 5

# second platform
python obd_rq1a.py                                             # Table 4
python obd_market.py                                           # second-platform audit

# design checks (Sec 5.1) and the certified least-core interval (Sec 5.4, Table 5)
python design_checks.py
python balancedness.py                                         # paired empty-core test (Sec 5.4)

# sensitivity of the verdicts to the number of priced configurations (Sec 4)
for R in 100 200 400 1000; do
  NFAM=$R python lean_audit.py R$R 0.02 coalition_mean is_click
  NFAM=$R python shapley_direct.py _R$R 0.02 coalition_mean is_click
done

# the impression contract in the semi-synthetic world (Sec 5.2)
SYN_UNIT=imp SYN_TAG=_imp python synthetic.py 8 20             # ~12 min

# assembly
python spec_surface.py                                         # Table 7
python make_figure1.py                                         # Figure 1
python make_figure2.py                                         # Figure 2
```

`spec_surface.py` prints the LaTeX body of the specification table and warns if
any row was produced under a different `L`, which is the check that the verdicts
really are simultaneous.

## 5. Long-running jobs

These back single rows or sentences in the paper and are separated because they
are slow.

```
python synthetic.py 12 20      # ~20 min. Table 3, M = 12 column.
python granularity.py 16       # ~35 min. Table 8, M = 16 row (65,536 coalitions).
python creator100.py           # ~1 h. At M = 100 individual creators the rarest
                               # audited creator receives one randomized
                               # impression, so certificates there are vacuous.
```

## 6. Where each paper number comes from

| Paper element | Script | Result file |
|---|---|---|
| Sec 5.1 checks of the sampling assumptions (chi-square tests, carryover) | `design_checks.py` | `results/design_checks.json` |
| Sec 4 / Table 2 configuration registry | (static) | `configurations.csv` |
| Table 2 family size, L | `lean_audit.py` | `L`, `family` in any `results/leanaudit_*.json` |
| Theorem 1, rho and W on KuaiRand | `lean_audit.py` | `folds` in `results/leanaudit_main.json` |
| Sec 5.2 / Table 3 semi-synthetic validation; Figure 2c | `synthetic.py` | `results/synthetic_M{4,8,12}.json`, `results/synthetic_M*_reps.csv`, `results/synthetic_M8_rep0.npz` |
| Table 4 dual-policy validation | `obd_rq1a.py` | `results/obd_rq1a_report.md` |
| Table 5 contract comparison | `lean_audit.py` (`main`, `imp`), `design_checks.py` | `results/leanaudit_{main,imp}.json`, `results/design_checks.json` |
| Sec 5.3 volume-value correlation | `tau_beta.py` | `results/tau_beta.json` |
| Table 6 valuation baselines | `rq6_baselines.py`, then `lean_rq6.py` | `results/rq6_table.csv`, `results/lean_rq6_table.csv` |
| Sec 5.4 paired blocking verdicts (both payouts) | `lean_audit.py` | `engagement_share_paired`, `uM_grand_paired` in `results/leanaudit_main.json` |
| Sec 5.4 paired empty-core (balancedness) test | `balancedness.py` | `results/balancedness.json` |
| Sec 4 sensitivity to R | `lean_audit.py`, `shapley_direct.py` at `NFAM` = 100, 200, 400, 1000 | `results/leanaudit_R*.json`, `results/shapley_direct_R*.json` |
| Sec 5.2 impression-unit coverage in the semi-synthetic world | `synthetic.py` with `SYN_UNIT=imp` | `results/synthetic_M8_imp.json` |
| Sec 5.4 certified least-core interval | `design_checks.py` | `least_core_monotone` in `results/design_checks.json` |
| Sec 5.4 catalog game | `lean_audit.py` | `vK`, `eK` in `results/leanaudit_main.npz` |
| Sec 5.4 randomized-slice click shares | `lean_audit.py` | `rclick_folds` in `results/leanaudit_main.npz` |
| Sec 5.4 head share, ratio bound; Figure 1 | `shapley_direct.py`, `make_figure1.py` | `results/shapley_direct.json` |
| Sec 5.5 monotonicity failures | `lean_audit.py`, `lean_pooled.py` | `monotonicity` in `results/leanaudit_{main,pooled,b001,b005}.json` |
| Sec 5.6 placebo controls | `make_groups.py`, `lean_audit.py`, `placebo_seeds.py` | `results/leanaudit_placebo.json`, `results/placebo_seeds.{json,csv}`, `results/leanaudit_placebo_s*.json` |
| Sec 5.6 positive control | `make_groups.py`, `lean_audit.py`, `shapley_direct.py` | `results/leanaudit_quality.json`, `results/shapley_direct_quality.json` |
| Sec 5.6 pooling helps prediction | `complementarity.py` | `results/complementarity.json` |
| Sec 5.6 monotonicity / superadditivity counts | `lean_audit.py`, `lean_pooled.py` | `vC` in `results/leanaudit_{main,pooled}.npz` |
| Sec 5.7 / Table 7 specification surface | `spec_surface.py` | `results/spec_surface.csv` |
| Sec 5.7 blocking surplus vs width | `lean_audit.py` | `vC`, `eC`, `share` in `results/leanaudit_{main,gmean}.npz` |
| Sec 4 cost of honest pricing | `lean_audit.py` at `NFAM=1` | `results/leanaudit_r1.json` |
| Sec 5.8 / Table 8 granularity; Figure 2a | `granularity.py` | `results/granularity.json`, `results/granularity_M*.npz` |
| Sec 5.8 traffic frontier; Figure 2b | `lean_extra.py frontier` | `results/lean_frontier.csv` |
| Sec 5.8 second platform | `obd_market.py` | `results/obd_market.json` |
| Sec 5.9 individual-creator resolution | `creator100.py` | `results/creator100.json` |

## 7. Notes on the protocol

- **Paired verdicts.** A coalition's excess over a payout, v(C) - theta(C), is
  certified as one per-user statistic (`contract.PairedExcess`): for the
  engagement payout D_u(C) = T_u(C) - S_C T_u([M]), for the theory payout
  D_u(C) = T_u(C) - sum_{a in C} T_u^a([M]). This uses the strong correlation
  between the two terms; the unpaired verdicts (separate half-widths added) are
  still reported in the JSON as `engagement_share` and `uM_grand`.
- **Cross-fitted propensities.** Each evaluation fold's group shares `p_hat` are
  computed on the randomized impressions of the *other* fold's users
  (`contract.py: fold_shares`), so they are constants given that fold and every
  user statistic stays independent. Their own estimation error is certified by
  an empirical Bernstein bound on the group indicators, giving `rho`, and every
  half-width is widened to `(eps + rho * v_hat) / (1 - rho)`
  (`contract.py: corrected`). The Shapley certificates add the matching term
  `rho * sum_C c_|C| (v_up(C+i) + v_up(C))`.
- **The sampling unit is the user, not the impression.** Impressions from one
  user are dependent, so impression-level certificates are too narrow rather
  than merely different. Pass `--imp` to `lean_audit.py` to reproduce the
  impression contract for comparison.
- **Cross-fitting** is by user parity with K = 2, so no user contributes to both
  training and evaluation. `U` in the certificates is the number of evaluation
  users in a fold.
- **`gm.py`** is the general-M engine used by `granularity.py` and
  `synthetic.py`. It implements the same estimator, contract and verdicts as
  `lean_audit.py` with streaming accumulators so that M = 16 fits in memory; its
  M = 8 output reproduces the main audit exactly.
- **Do not read monotonicity of the creator game as evidence that pooling
  works.** It is nearly structural, since adding a group appends a non-negative
  term, and it holds under both training maps. `complementarity.py` runs the
  test that does discriminate: held-out log loss on a group's own impressions,
  fitting on that group alone versus on the grand coalition.
- **`author_groups.csv` is shipped rather than recomputed.** Ties at the octile
  boundaries are broken by the original ordering; recomputing the exposure
  ranking from scratch reassigns a handful of boundary authors and would shift
  the audited numbers slightly. `make_groups.py` derives the two control
  groupings from it deterministically.

## 8. Runtime (laptop CPU)

| Stage | Time |
|---|---|
| One `lean_audit.py` configuration | ~20 s |
| One `lean_pooled.py` configuration | ~30 s (512 model refits) |
| One `shapley_direct.py` configuration | ~15 s |
| `placebo_seeds.py 20` | ~7 min |
| `lean_extra.py frontier` | ~3 min |
| `synthetic.py 8 100` | ~6 min |
| `granularity.py 4 6 8 12` | ~2 min |
| `rq6_baselines.py` | ~6 min |
| `obd_market.py` | ~5 min |

The five categorical user features collapse to 1,813 distinct profiles, so
models are fitted on aggregated profile counts (exact by sufficiency) and
serving distributions are computed on the profile grid rather than per row.
