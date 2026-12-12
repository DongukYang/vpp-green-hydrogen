"""
s1_commitment_quantile.py — day-ahead commitment at an upper quantile of the forecast (Section 3.4 (iii))
=========================================================================================================
The two-stage result of Section 2.2 commits VPP1 day-ahead at the mean forecast, and real-time
redispatch then supplies most of the absorption. A more cautious operator could commit at an upper
quantile and capture more surplus day-ahead. This script repeats the commitment at the 75th, 90th and
95th percentiles and reports what is gained (day-ahead volume that can be executed) and what it costs
(volume committed but not deliverable).

Frame. The two-stage figures of the main text use the WF-21 profile scaled to the study network, on which
real-time-only absorption is 5.13 GWh. This sensitivity is evaluated on the metered series itself, on
which it is 6.56 GWh. The conclusion is the same in both frames; do not mix their numbers.

Method
  1. sigma  = standard deviation of the day-ahead forecast residuals on the training years
  2. P_q(t) = mean forecast(t) + z_q sigma            (Gaussian quantile)
  3. S_q(t) = max(P_q(t) - E, 0)                      (committed surplus)
  4. DA(t)  = min(rating, S_q(t))                     (day-ahead commitment)
  5. executable(t) = min(DA(t), S_actual(t));  over-commitment(t) = DA(t) - executable(t)
  6. real-time share = (real-time-only - executable) / real-time-only

Input : pred_series.csv (02_forecast.py)
Output: quantile_sensitivity.csv
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vppgh.paths import OUT  # noqa: E402

CAP_EL = 8.0  # VPP1 electrolyzer rating [MW]
E_EXPORT = 6.0  # VPP1 firm export limit [MW]
SIGMA = 3.75  # standard deviation of the forecast residuals on the training years [MW]
QUANTILES = [0.75, 0.90, 0.95]

ps = pd.read_csv(os.path.join(OUT, "pred_series.csv"), index_col=0)
y = ps["y"].values  # metered generation [MW]
p = ps["p_hyb"].values  # mean day-ahead forecast [MW]

S_act = np.clip(y - E_EXPORT, 0, None)
rt_only = np.minimum(CAP_EL, S_act).sum() / 1e3  # GWh

rows = []
for q in QUANTILES:
    S_q = np.clip(p + norm.ppf(q) * SIGMA - E_EXPORT, 0, None)
    da = np.minimum(CAP_EL, S_q)
    exe = np.minimum(da, S_act)
    over = da - exe
    rows.append(
        dict(
            quantile=f"P{int(q*100)}",
            DA_committed_GWh=da.sum() / 1e3,
            DA_executable_GWh=exe.sum() / 1e3,
            overcommit_GWh=over.sum() / 1e3,
            imbalance_ratio=over.sum() / max(exe.sum(), 1e-9),
            RT_share_pct=100 * (rt_only - exe.sum() / 1e3) / rt_only,
        )
    )

df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, "quantile_sensitivity.csv"), index=False)

print(f"metered series, rating {CAP_EL:.0f} MW, export limit {E_EXPORT:.0f} MW")
print(f"real-time-only absorption = {rt_only:.3f} GWh\n")
print(df.round(2).to_string(index=False))
print(f"\nlargest over-commitment = {df.imbalance_ratio.max():.1f} x the delivered energy")
