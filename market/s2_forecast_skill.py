"""
s2_forecast_skill.py — real-time share against the skill of the day-ahead forecast (Section 3.4 (iii))
======================================================================================================
(a) The forecast of WF-21 uses lagged generation and daily station weather only (R2 = 0.23). To see whether
    the large real-time share follows from that modest skill, the mean forecast is moved towards perfect
    foresight,

        W_lambda(t) = lambda W(t) + (1 - lambda) W_hat(t),    lambda in [0, 1],

    which raises R2 continuously from the value achieved (lambda = 0) to 1. Blending with the realization
    restores the peaks that day-ahead smoothing removes. For each skill level the day-ahead commitment,
    its executable part and the real-time share are recomputed on the metered series (rating 8 MW, export
    limit 6 MW, real-time-only absorption 6.56 GWh; the frame of s1_commitment_quantile.py).
(b) Persistence forecast for all three VPPs: each VPP plans day-ahead with the surplus of the same hour of
    the previous day, on the profiles of the study network.

Inputs : pred_series.csv (02_forecast.py), game_hourly.npz (03_market_game.py)
Outputs: skill_sensitivity.csv, persistence_shares.csv
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vppgh.case import VPPS  # noqa: E402
from vppgh.paths import OUT  # noqa: E402

CAP_EL = 8.0  # VPP1 electrolyzer rating [MW]
E_EXPORT = 6.0  # VPP1 firm export limit [MW]
LAMBDAS = [0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0]
R2_GRID = [0.23, 0.40, 0.60, 0.80]  # values quoted in the paper

# ---------------------------------------------------------------- (a) forecast skill
ps = pd.read_csv(os.path.join(OUT, "pred_series.csv"), index_col=0)
y = ps["y"].values  # metered generation [MW]
hat = ps["p_hyb"].values  # mean day-ahead forecast [MW]

S_act = np.clip(y - E_EXPORT, 0.0, None)
rt_only = np.minimum(CAP_EL, S_act).sum() / 1e3  # GWh


def r_squared(p):
    return 1.0 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


rows = []
for lam in LAMBDAS:
    p = lam * y + (1.0 - lam) * hat
    S_f = np.clip(p - E_EXPORT, 0.0, None)
    da = np.minimum(CAP_EL, S_f)
    exe = np.minimum(da, S_act)
    rows.append(
        dict(
            blend_lambda=lam,
            R2=r_squared(p),
            DA_executable_GWh=exe.sum() / 1e3,
            RT_share_pct=100.0 * (rt_only - exe.sum() / 1e3) / rt_only,
        )
    )

df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, "skill_sensitivity.csv"), index=False)

print(f"metered series, rating {CAP_EL:.0f} MW, export limit {E_EXPORT:.0f} MW")
print(f"real-time-only absorption = {rt_only:.3f} GWh\n")
print(df.round(3).to_string(index=False))
print("\ninterpolated onto the R2 values quoted in the paper:")
for t in R2_GRID:
    s = np.interp(t, df.R2.values, df.RT_share_pct.values)
    print(f"  R2 = {t:.2f}  ->  real-time share {s:.0f} %")

# ---------------------------------------------------------------- (b) persistence forecast, three VPPs
g = np.load(os.path.join(OUT, "game_hourly.npz"))
rows = []
for v, cfg in VPPS.items():
    S = g["S_" + v]
    S_fc = np.concatenate([S[:24], S[:-24]])  # surplus of the same hour of the previous day
    da = np.minimum(cfg["el_mw"], S_fc)
    exe = np.minimum(da, S)
    rt = np.minimum(cfg["el_mw"], S)
    rows.append(
        dict(
            vpp=v,
            RT_only_GWh=rt.sum() / 1e3,
            DA_executable_GWh=exe.sum() / 1e3,
            RT_share_pct=100.0 * (rt.sum() - exe.sum()) / rt.sum(),
        )
    )
pp_ = pd.DataFrame(rows)
pp_.to_csv(os.path.join(OUT, "persistence_shares.csv"), index=False)
print("\npersistence forecast (24 h), profiles of the study network:")
print(pp_.round(2).to_string(index=False))
