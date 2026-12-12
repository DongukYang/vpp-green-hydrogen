"""
s6_loss_factors.py — loss factor of each candidate bus and delivered cost of hydrogen (Sections 2.4, 3.3, 3.4 (iv); Eqs. 10 and 14)
===================================================================================================================================
Loss factor of bus n, Eq. (10): the active losses that the 20 MW plant adds when connected at bus n,
divided by its power,

    LF_n = [ loss(n) - loss(no plant) ] / 20 MW,

at the peak-surplus snapshot and, for comparison, without any wind injection. The levelized cost per
kilogram delivered is LCOH / (1 - LF_n), Eq. (14). Conventions as in step 3 of 05_siting.py: generator
reactive-power limits enforced, Q = 0.10 P, losses of lines and transformers.

Inputs : game_hourly.npz (03), siting_results.csv (05), econ_summary.csv (06)
Output : loss_factors.csv
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pandapower as pp
import pandapower.networks as pn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vppgh.case import VPP_BUS  # noqa: E402
from vppgh.paths import OUT  # noqa: E402

warnings.filterwarnings("ignore")
P_EL, Q_RATIO = 20.0, 0.10

# peak-surplus snapshot, candidate buses with their loadability margin, levelized cost of the plant
d = np.load(f"{OUT}/game_hourly.npz")
t_pk = int(np.argmax(d["S_tot"]))
snap = {b: float(d[f"S_{v}"][t_pk]) for v, b in VPP_BUS.items()}
lam = pd.read_csv(f"{OUT}/siting_results.csv").set_index("bus")["lam"]
CANDS = [int(b) for b in lam.index]  # the candidates that can host the 20 MW plant
LCOH0 = float(pd.read_csv(f"{OUT}/econ_summary.csv")["LCOH_USD_kg"].iloc[0])
print(f"snapshot hour {t_pk}; {len(CANDS)} candidate buses; LCOH = {LCOH0:.4f} USD/kg")


def losses(inj, bus=None, p=P_EL):
    """Active losses of lines and transformers [MW]."""
    net = pn.case30()
    for b, pw in inj.items():
        if pw > 0:
            pp.create_sgen(net, b, p_mw=pw, q_mvar=0.0)
    if bus is not None:
        pp.create_load(net, bus, p_mw=p, q_mvar=p * Q_RATIO)
    pp.runpp(net, enforce_q_lims=True, numba=False)
    return float(net.res_line.pl_mw.sum() + net.res_trafo.pl_mw.sum())


def sweep(inj):
    L0 = losses(inj)
    rows = []
    for b in CANDS:
        dL = losses(inj, b) - L0
        LF = dL / P_EL
        rows.append(dict(bus=b, dL_MW=dL, LF_pct=100 * LF, LCOH_delivered=LCOH0 / (1 - LF)))
    return L0, pd.DataFrame(rows).set_index("bus")


L0_pk, pk = sweep(snap)  # peak-surplus snapshot
L0_nw, nw = sweep({b: 0.0 for b in snap})  # no wind injection
best = CANDS[0]
mLF = losses(snap, best, P_EL + 1.0) - losses(
    snap, best, P_EL
)  # marginal loss factor of the selected bus (20 -> 21 MW)

res = pk.rename(columns=lambda c: c + "_peak").join(nw.rename(columns=lambda c: c + "_nowind"))
res["lam"] = lam
res["LF_marginal_pct"] = np.nan
res.loc[best, "LF_marginal_pct"] = 100 * mLF
res.to_csv(f"{OUT}/loss_factors.csv")

rho = float(np.corrcoef(pk.LF_pct.rank(), lam.loc[CANDS].rank())[0, 1])
print(f"losses without the plant: {L0_pk:.4f} MW at the peak snapshot, {L0_nw:.4f} MW without wind")
print(
    f"bus {best}: added losses {pk.loc[best, 'dL_MW']:.3f} MW, loss factor {pk.loc[best, 'LF_pct']:.2f} % "
    f"(marginal {100 * mLF:.2f} %), rank {int(pk.LF_pct.rank().loc[best])} of {len(CANDS)} by losses"
)
print(
    f"delivered cost at bus {best}: {pk.loc[best, 'LCOH_delivered']:.3f} USD/kg "
    f"({nw.loc[best, 'LCOH_delivered']:.3f} without wind); across the candidates "
    f"{pk.LCOH_delivered.min():.2f}-{pk.LCOH_delivered.max():.2f} USD/kg"
)
print(f"Spearman rank correlation of the loss factor with the loadability margin: {rho:.2f}")
