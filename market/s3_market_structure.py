"""
s3_market_structure.py — price of anarchy across market structures (Section 3.4 (i), Table 11(b)-(c))
======================================================================================================
(b) Sign of the net marginal cost. The hydrogen price is lowered from 6 to 2 USD/kg, which moves the net
    marginal cost c of electrolysis from -35.8 to +43.4 USD/MWh. With c > 0 the surplus of a VPP caps its
    absorption less often and the game is less often decided by the bounds.
(c) Slope of the flexibility price: b = 4, 8, 16 USD/MWh per MW.
    Concentration: the hourly surplus of all sites is reallocated among the three VPPs so that the largest
    holds a share x of it, the other two keeping their proportions; the electrolyzer ratings are not
    binding (each VPP is bounded by its surplus). x = 1 is a single aggregator.
    This last sweep is a reconstruction: the script that produced the row of Table 11(c) was not kept, and
    the values here agree with the printed ones to 0.01.

Input : game_hourly.npz (03_market_game.py)
Outputs: market_cost_sweep.csv, market_slope_sweep.csv, market_share_sweep.csv
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vppgh.case import A_CURT as A, B_SLOPE as B, C_CAP, C_CST, C_OM, C_W, MC, SEC, VPPS  # noqa: E402
from vppgh.paths import OUT  # noqa: E402

g = np.load(os.path.join(OUT, "game_hourly.npz"))
S = {v: g["S_" + v] for v in VPPS}
S_tot = sum(S.values())
a_t = np.where(S_tot > 1e-6, A, 0.0)
sh = S_tot > 1e-6


def game(S, rating, mc=MC, b=B):
    """Equilibrium and social optimum of the hourly game with bounds min{rating, S}.
    Returns (q per VPP, total at equilibrium, total at the optimum, price of anarchy)."""
    QMAX = {v: np.minimum(rating[v], S[v]) for v in S}
    cap = sum(QMAX.values())
    q = {v: 0.5 * QMAX[v] for v in S}
    for _ in range(300):
        for v in S:
            q[v] = np.clip((a_t - b * sum(q[u] for u in S if u != v) - mc) / (2 * b), 0, QMAX[v])
    Qn = sum(q.values())
    Qs = np.minimum(np.clip((a_t - mc) / b, 0, None), cap)

    def W(Q):
        return (a_t * Q - 0.5 * b * Q**2 - mc * Q).sum()

    return q, Qn, Qs, W(Qs) / W(Qn)


RATING = {v: VPPS[v]["el_mw"] for v in VPPS}

# ---------------------------------------------------------------- (b) hydrogen price / sign of c
rows = []
for ph in [6.0, 5.0, 4.19, 3.5, 3.0, 2.0]:
    mc = (C_OM + C_W + C_CAP + C_CST) - ph / SEC * 1000
    q, Qn, Qs, poa = game(S, RATING, mc=mc)
    allb = np.all(
        [(q[v] >= np.minimum(RATING[v], S[v]) - 1e-6) & (S[v] <= RATING[v] + 1e-6) | ~(S[v] > 1e-6) for v in VPPS], 0
    )
    rows.append(
        dict(
            P_H2=ph,
            c=mc,
            Nash_GWh=Qn.sum() / 1e3,
            SO_GWh=Qs.sum() / 1e3,
            PoA=poa,
            hours_all_bounds_binding_pct=100 * allb[sh].mean(),
        )
    )
cost = pd.DataFrame(rows)
cost.to_csv(os.path.join(OUT, "market_cost_sweep.csv"), index=False)
print("(b) hydrogen price and net marginal cost")
print(cost.round(3).to_string(index=False))

# ---------------------------------------------------------------- (c) slope of the flexibility price
rows = []
for b in [4.0, 8.0, 16.0]:
    q, Qn, Qs, poa = game(S, RATING, b=b)
    rows.append(dict(b=b, Nash_GWh=Qn.sum() / 1e3, SO_GWh=Qs.sum() / 1e3, PoA=poa))
slope = pd.DataFrame(rows)
slope.to_csv(os.path.join(OUT, "market_slope_sweep.csv"), index=False)
print("\n(c) slope of the flexibility price")
print(slope.round(3).to_string(index=False))

# ---------------------------------------------------------------- (c) share of the largest VPP
tot = {v: S[v].sum() for v in VPPS}
big = max(tot, key=tot.get)
rest = [v for v in VPPS if v != big]
w = {v: tot[v] / sum(tot[u] for u in rest) for v in rest}  # proportions of the two smaller VPPs
free = {v: np.inf for v in VPPS}
rows = []
for x in [1 / 3, 0.5, tot[big] / sum(tot.values()), 0.85, 1.0]:
    Sx = {big: x * S_tot, **{v: (1 - x) * w[v] * S_tot for v in rest}}
    q, Qn, Qs, poa = game(Sx, free)
    rows.append(dict(largest_share_pct=100 * x, Nash_GWh=Qn.sum() / 1e3, SO_GWh=Qs.sum() / 1e3, PoA=poa))
share = pd.DataFrame(rows)
share.to_csv(os.path.join(OUT, "market_share_sweep.csv"), index=False)
print("\n(c) share of the largest VPP (reconstruction)")
print(share.round(3).to_string(index=False))
