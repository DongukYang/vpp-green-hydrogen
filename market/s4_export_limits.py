"""
s4_export_limits.py — severity of the scenario: firm export limits scaled (Section 3.4 (vi), Table S5)
=======================================================================================================
All four firm export limits are multiplied by a common factor (1 to 2.5), the surplus is rebuilt from the
profiles of the evaluation year, and the hourly game is solved again. Reported: surplus, share of the
generation of the dominant site above its limit, absorption at equilibrium and at the social optimum,
price of anarchy, and how often the bounds bind.

Input : profiles.npz (01_prepare_data.py)
Output: export_sweep.csv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vppgh.case import A_CURT as a, B_SLOPE as b, EXPORT_LIMIT, MC as c, NAMES, VPPS  # noqa: E402
from vppgh.paths import OUT  # noqa: E402

m = np.load(f"{OUT}/profiles.npz")
W = {s: m["W_" + s] for s in EXPORT_LIMIT}
QBAR = np.array([VPPS[n]["el_mw"] for n in NAMES])  # electrolyzer ratings of VPP1, VPP2, VPP3


def surplus(scale):
    E = {k: v * scale for k, v in EXPORT_LIMIT.items()}
    S = {k: np.clip(W[k] - E[k], 0, None) for k in W}
    Sk = np.vstack([S["WF-21"], S["WF-9"], S["WF-14a"] + S["WF-14b"]])  # 3 x T
    spill = S["WF-9"].sum() / W["WF-9"].sum()
    return Sk, spill


def nash_hour(bnd):
    """Projected Gauss-Seidel best response of one hour."""
    q = bnd / 2.0
    for _ in range(300):
        q_old = q.copy()
        for k in range(3):
            br = (a - c - b * (q.sum() - q[k])) / (2 * b)
            q[k] = min(max(br, 0.0), bnd[k])
        if np.abs(q - q_old).max() < 1e-8:
            break
    return q


def welfare(Q):
    return a * Q - 0.5 * b * Q**2 - c * Q


def run(scale):
    Sk, spill = surplus(scale)
    T = Sk.shape[1]
    Wne = Wso = 0.0
    Qne = Qso = 0.0
    n_all = n_vpph = n_vpph_den = n_sur = 0
    for t in range(T):
        bnd = np.minimum(Sk[:, t], QBAR)
        if bnd.sum() <= 1e-9:
            continue
        n_sur += 1
        q = nash_hour(bnd)
        Q = q.sum()
        Qs = min(bnd.sum(), (a - c) / b)
        Wne += welfare(Q)
        Wso += welfare(Qs)
        Qne += Q
        Qso += Qs
        binding = (q >= bnd - 1e-6) & (bnd > 1e-9)
        n_all += int(binding.all())
        has = bnd > 1e-9
        n_vpph += int((binding & has).sum())
        n_vpph_den += int(has.sum())
    return dict(
        scale=scale,
        surplus_GWh=Sk.sum() / 1e3,
        spill_WF9_pct=100 * spill,
        Nash_GWh=Qne / 1e3,
        SO_GWh=Qso / 1e3,
        PoA=Wso / Wne,
        bind_all3_pct=100 * n_all / n_sur,
        bind_perVPPhour_pct=100 * n_vpph / n_vpph_den,
    )


rows = [run(s) for s in [1.0, 1.25, 1.5, 2.0, 2.5]]
df = pd.DataFrame(rows).round(3)
df.to_csv(f"{OUT}/export_sweep.csv", index=False)
print(df.to_string(index=False))
