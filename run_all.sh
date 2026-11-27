#!/usr/bin/env bash
# Reproduce every number, table and figure in the paper (section 4 of README.md).
# Requires the two datasets in data/ (README section 2). ~35 minutes on a laptop CPU.
set -euo pipefail
export NFAM=40   # prices the union bound over all reported configurations

python make_groups.py
python propensity_check.py
python lean_audit.py  main   0.02 coalition_mean is_click
python lean_audit.py  b001   0.01 coalition_mean is_click
python lean_audit.py  b005   0.05 coalition_mean is_click
python lean_audit.py  gmean  0.02 global_mean    is_click
python lean_audit.py  lview  0.02 coalition_mean long_view
python lean_audit.py  imp    0.02 coalition_mean is_click --imp
NFAM=1 python lean_audit.py r1 0.02 coalition_mean is_click
GROUPS_CSV=author_groups_placebo.csv python lean_audit.py placebo 0.02 coalition_mean is_click
GROUPS_CSV=author_groups_quality.csv python lean_audit.py quality 0.02 coalition_mean is_click
python lean_pooled.py pooled       0.02 coalition_mean is_click
python lean_pooled.py pooled_gmean 0.02 global_mean    is_click
python shapley_direct.py
python shapley_direct.py _b001  0.01 coalition_mean is_click
python shapley_direct.py _b005  0.05 coalition_mean is_click
python shapley_direct.py _gmean 0.02 global_mean    is_click
python shapley_direct.py _lview 0.02 coalition_mean long_view
GROUPS_CSV=author_groups_placebo.csv python shapley_direct.py _placebo
GROUPS_CSV=author_groups_quality.csv python shapley_direct.py _quality
python placebo_seeds.py 20
python complementarity.py
python lean_extra.py frontier
python rq6_baselines.py
python lean_rq6.py
python tau_beta.py
python synthetic.py 4 100
python synthetic.py 8 100
SYN_REP0_ONLY=1 python synthetic.py 8 1
python granularity.py 4 6 8 12
python obd_rq1a.py
python obd_market.py
python design_checks.py
python balancedness.py
for R in 100 200 400 1000; do NFAM=$R python lean_audit.py R$R 0.02 coalition_mean is_click; NFAM=$R python shapley_direct.py _R$R 0.02 coalition_mean is_click; done
SYN_UNIT=imp SYN_TAG=_imp python synthetic.py 8 20
python spec_surface.py
python make_figure1.py
python make_figure2.py
echo "Done. Long jobs (synthetic.py 12 20, granularity.py 16, creator100.py): README section 5."
