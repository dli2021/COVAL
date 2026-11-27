# RQ1(a): OBD dual-policy validation of the OPE layer

protocol: time-averaged empirical target policy (OBP standard); 95% EB certificates on IPS; SNIPS reported alongside.

| campaign   | direction   |   n_source |   ground_truth |    ips |   snips |   eb95 |   rel_err_ips |   rel_err_snips |      max_w |   mean_w | covered   |
|:-----------|:------------|-----------:|---------------:|-------:|--------:|-------:|--------------:|----------------:|-----------:|---------:|:----------|
| all        | random->bts |    1374327 |         0.0050 | 0.0050 |  0.0050 | 0.0004 |        0.0169 |          0.0156 |     9.6419 |   1.0013 | True      |
| all        | bts->random |   12357200 |         0.0035 | 0.0034 |  0.0033 | 0.0093 |        0.0136 |          0.0521 | 12986.7863 |   1.0406 | True      |
| men        | random->bts |     452949 |         0.0067 | 0.0062 |  0.0063 | 0.0008 |        0.0831 |          0.0691 |     8.0638 |   0.9850 | True      |
| men        | bts->random |    4077727 |         0.0051 | 0.0052 |  0.0047 | 0.0648 |        0.0238 |          0.0740 | 30541.4283 |   1.1057 | True      |
| women      | random->bts |     864585 |         0.0064 | 0.0064 |  0.0064 | 0.0005 |        0.0064 |          0.0085 |     6.5519 |   0.9980 | True      |
| women      | bts->random |    7765497 |         0.0048 | 0.0046 |  0.0044 | 0.0261 |        0.0447 |          0.0836 | 23360.4154 |   1.0425 | True      |

CI coverage: 6/6 = 100% (nominal 95%; small-family check)

caveats: BTS is nonstationary within the week; the time-averaged empirical target policy is the OBP-standard approximation — residual gap between on-policy mean and averaged-policy value is folded into the reported error (conservative for us).