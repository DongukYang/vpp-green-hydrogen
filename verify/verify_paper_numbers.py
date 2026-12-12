#!/usr/bin/env python3
"""
verify_paper_numbers.py — compare the outputs of the scripts with the values printed in the paper
==================================================================================================
Reads the summary files that the scripts write to results/ and checks them against the numbers reported
in the paper and its Supplementary Material. Every check names the place in the paper, the printed value,
the value found and the tolerance.

    python verify/verify_paper_numbers.py               # outputs of your own run in results/
    python verify/verify_paper_numbers.py --results DIR # summary files kept in another folder
    python verify/verify_paper_numbers.py --strict      # a missing file counts as a failure
    python verify/verify_paper_numbers.py --group market siting   # groups: market, siting, plant, network, shared

Exit code 0: every available check passes. 1: at least one FAIL (or MISSING with --strict).

Tolerances. Game, siting, power-flow and unit-commitment results are deterministic and reproduce to the
printed precision (half a unit of the last printed digit). Quantities that depend on the forecast
(Table S2, the executed day-ahead volume, the quantile and skill sensitivities) depend on the XGBoost
build and platform; they are marked "forecast-dependent" and checked with a 5 % relative tolerance.
Counts of hours in which a line is within 0.1 % of its rating can move by an hour with the tolerance of
the interior-point solver; they are checked with a tolerance of two hours.
The results of the paper on the 148-bus distribution system need the model of that network, which is not
part of this repository, and are not checked. They include the shared-limit cases of Table 11(d) and
Supplementary Table S8(c), whose capacities come from that model.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vppgh.paths import RESULTS                                         # noqa: E402

WORK = str(RESULTS)
RESULTS_LIST = []          # (group, label, expected, observed, tol, status)


def rec(group, label, expected, observed, tol, rel=False):
    if observed is None or (isinstance(observed, float) and np.isnan(observed)):
        RESULTS_LIST.append((group, label, expected, None, tol, "MISSING")); return
    if isinstance(expected, str):
        ok = (str(observed) == expected)
    else:
        err = abs(float(observed) - float(expected))
        ok = err <= (tol * abs(float(expected)) if rel else tol) + 1e-9
    RESULTS_LIST.append((group, label, expected, observed, tol, "PASS" if ok else "FAIL"))


def csv(name):
    p = os.path.join(WORK, name)
    return pd.read_csv(p) if os.path.exists(p) else None


def row(df, **cond):
    if df is None: return None
    m = np.ones(len(df), bool)
    for k, v in cond.items():
        m &= (df[k] == v).values if not isinstance(v, float) else np.isclose(df[k].values, v)
    return df[m].iloc[0] if m.any() else None


def g(r, col):
    return None if (r is None or col not in r.index) else float(r[col])      # absent column -> MISSING


FD = " (forecast-dependent)"


# ----------------------------------------------------------------------------------------- market layer
def check_market():
    G = "market"
    gr = csv("game_results.csv"); r = None if gr is None else gr.iloc[0]
    rec(G, "Sec. 2.1 / Table 8: annual surplus [GWh]", 33.29, g(r, "surplus_GWh"), 0.005)
    rec(G, "Sec. 3.1 / Table 8: equilibrium absorption [GWh]", 22.77, g(r, "absorbed_NE_GWh"), 0.005)
    rec(G, "Sec. 2.3 / Table 8: social optimum [GWh]", 28.72, g(r, "absorbed_SO_GWh"), 0.005)
    rec(G, "Sec. 3.1: price of anarchy", 1.094, g(r, "PoA"), 0.0005)
    rec(G, "Abstract / Sec. 1: welfare forgone by competition [%] (1 - 1/PoA)", 8.6, None if r is None else 100 * (1 - 1 / float(r["PoA"])), 0.05)
    rec(G, "Sec. 3.1 / Table 8: equilibrium with the VPP batteries [GWh]", 27.32, g(r, "absorbed_NE_ESS_GWh"), 0.005)
    rec(G, "Sec. 3.1: contribution of the VPP batteries [GWh]", 4.55, None if r is None else float(r["absorbed_NE_ESS_GWh"]) - float(r["absorbed_NE_GWh"]), 0.005)
    rec(G, "Sec. 3.1 / Table 8: equilibrium share of the surplus [%]", 68.4, None if r is None else 100 * float(r["absorbed_NE_GWh"]) / float(r["surplus_GWh"]), 0.05)
    rec(G, "Sec. 3.1 / Table 8: share with the VPP batteries [%]", 82.1, None if r is None else 100 * float(r["absorbed_NE_ESS_GWh"]) / float(r["surplus_GWh"]), 0.05)
    rec(G, "Table 11(a): social optimum with storage, same feasible set [GWh]", 30.72, g(r, "absorbed_SO_ESS_GWh"), 0.005)
    rec(G, "Sec. 3.4 (ii) / Table 11(a): gap to the optimum without storage [GWh]", 5.95, None if r is None else float(r["absorbed_SO_GWh"]) - float(r["absorbed_NE_GWh"]), 0.005)
    rec(G, "Sec. 3.4 (ii) / Table 11(a): gap to the optimum with storage [GWh]", 3.40, None if r is None or "absorbed_SO_ESS_GWh" not in r.index else float(r["absorbed_SO_ESS_GWh"]) - float(r["absorbed_NE_ESS_GWh"]), 0.005)
    rec(G, "Sec. 2.3 / Table 11(b): surplus hours with every availability bound binding [%]", 54, g(r, "hours_all_bounds_binding_pct"), 0.5)
    for v, gwh, pct in [("VPP1", 5.56, 16.7), ("VPP2", 23.70, 71.2), ("VPP3", 4.02, 12.1)]:
        rec(G, f"Table 4: surplus of {v} [GWh]", gwh, g(r, f"surplus_{v}_GWh"), 0.005)
        rec(G, f"Table 4: share of {v} in the surplus [%]", pct,
            None if r is None or f"surplus_{v}_GWh" not in r.index else 100 * float(r[f"surplus_{v}_GWh"]) / float(r["surplus_GWh"]), 0.05)
    fr = csv("forecast_results.csv")
    for model, nmae, r2, tol in [("Persistence-24h", 10.70, -0.483, 0.001), ("Ridge", 7.98, 0.181, 0.001), ("ANN (MLP 64/32)", 8.33, 0.134, 0.02),
                                 ("XGBoost", 8.11, 0.222, 0.02), ("Hybrid Ridge+XGB", 7.83, 0.233, 0.02)]:
        r = row(fr, model=model)
        rec(G, f"Table S2: nMAE, {model} [%]" + (FD if tol > 0.001 else ""), nmae, g(r, "nMAE"), tol, rel=True)
        rec(G, f"Table S2: R2, {model}" + (FD if tol > 0.001 else ""), r2, g(r, "R2"), 0.0015 if tol <= 0.001 else 0.015)
    ts = csv("twostage.csv"); r = None if ts is None else ts.iloc[0]
    rec(G, "Sec. 2.3 / Table 2: real-time redispatch absorption, VPP1 [GWh]", 5.13, g(r, "RT_redispatch_GWh"), 0.005)
    rec(G, "Sec. 2.3 / Table 2: executed day-ahead plan, VPP1 [GWh]" + FD, 1.27, g(r, "DA_executed_GWh"), 0.05, rel=True)
    rec(G, "Sec. 3.1 / Table 8: real-time share of the two-stage absorption [%]" + FD, 75.2, g(r, "RT_gain_pct"), 0.05, rel=True)
    qs = csv("quantile_sensitivity.csv")
    for qn, exe, over in [("P75", 1.72, 2.11), ("P90", 3.41, 7.72), ("P95", 4.52, 16.18)]:
        r = row(qs, quantile=qn)
        rec(G, f"Sec. 2.3: executable day-ahead volume at {qn} [GWh]" + FD, exe, g(r, "DA_executable_GWh"), 0.05, rel=True)
        rec(G, f"Sec. 2.3: over-committed volume at {qn} [GWh]" + FD, over, g(r, "overcommit_GWh"), 0.05, rel=True)
    rec(G, "Sec. 3.4 (iii): real-time share with the plan committed at the 90th percentile [%]" + FD, 48, g(row(qs, quantile="P90"), "RT_share_pct"), 0.05, rel=True)
    sk = csv("skill_sensitivity.csv")
    rec(G, "Sec. 2.3: imbalance exposure at P95, over-committed volume per delivered volume" + FD, 3.6, g(row(qs, quantile="P95"), "imbalance_ratio"), 0.05, rel=True)
    rec(G, "Sec. 2.3: real-time share at the skill achieved, metered series [%]" + FD, 91, None if sk is None else float(sk.RT_share_pct.iloc[0]), 0.05, rel=True)
    for r2, share in [(0.4, 86), (0.6, 76), (0.8, 55)]:
        rec(G, f"Sec. 2.3 / 3.4 (iii): real-time share at a forecast skill of R2 = {r2} [%]" + FD, share,
            None if sk is None else float(np.interp(r2, sk.R2.values, sk.RT_share_pct.values)), 0.05, rel=True)
    rec(G, "Sec. 2.3: real-time-only absorption on the metered series [GWh]", 6.56, None if sk is None else float(sk.DA_executable_GWh.iloc[-1]), 0.005)
    ps = csv("persistence_shares.csv")
    rec(G, "Sec. 3.4 (iii): real-time share with a persistence forecast, lowest of the three VPPs [%]", 64, None if ps is None else ps.RT_share_pct.min(), 0.5)
    rec(G, "Sec. 3.4 (iii): real-time share with a persistence forecast, highest of the three VPPs [%]", 80, None if ps is None else ps.RT_share_pct.max(), 0.5)
    ex = csv("export_sweep.csv")
    for sc, sur, poa in [(1.25, 24.5, 1.094), (1.5, 17.6, 1.082), (2.0, 8.2, 1.005), (2.5, 2.6, 1.000)]:
        r = row(ex, scale=sc)
        rec(G, f"Sec. 3.4 (vi) / Table S5: surplus at export limits x{sc} [GWh]", sur, g(r, "surplus_GWh"), 0.05)
        rec(G, f"Table S5: price of anarchy at export limits x{sc}", poa, g(r, "PoA"), 0.0015)
    # market structure, Table 11(b)-(c)
    mc = csv("market_cost_sweep.csv")
    for ph, c, nash, bind, poa in [(6.0, -35.8, 22.77, 54, 1.094), (5.0, -16.0, 20.44, 49, 1.116), (4.19, 0.0, 18.33, 44, 1.130),
                                   (3.5, 13.7, 16.30, 40, 1.143), (3.0, 23.6, 14.72, 36, 1.153), (2.0, 43.4, 11.29, 29, 1.172)]:
        r = row(mc, P_H2=ph)
        rec(G, f"Table 11(b): net marginal cost at a hydrogen price of {ph:g} USD/kg [USD/MWh]", c, g(r, "c"), 0.05)
        rec(G, f"Table 11(b): equilibrium absorption at {ph:g} USD/kg [GWh]", nash, g(r, "Nash_GWh"), 0.005)
        rec(G, f"Table 11(b): surplus hours with all bounds binding at {ph:g} USD/kg [%]", bind, g(r, "hours_all_bounds_binding_pct"), 0.5)
        rec(G, f"Table 11(b): price of anarchy at {ph:g} USD/kg", poa, g(r, "PoA"), 0.0005)
    ms = csv("market_slope_sweep.csv")
    for b, poa in [(4.0, 1.00), (8.0, 1.09), (16.0, 1.16)]:
        rec(G, f"Sec. 3.4 (i) / Table 11(c): price of anarchy at a slope of {b:g} USD/MWh per MW", poa, g(row(ms, b=b), "PoA"), 0.005)
    mh = csv("market_share_sweep.csv")
    for i, (x, poa) in enumerate([(33, 1.03), (50, 1.04), (71, 1.07), (85, 1.11), (100, 1.17)]):
        r = None if mh is None else mh.iloc[i]
        rec(G, f"Table 11(c): price of anarchy with the largest VPP holding {x} % of the surplus (reconstruction)", poa, g(r, "PoA"), 0.01)
    # equilibrium at the own buses on the IEEE 30-bus network, Table S8(a)-(b)
    ne = csv("ne_deliverability_summary.csv"); r = None if ne is None else ne.iloc[0]
    rec(G, "Sec. 3.5 / Table S8(a): equilibrium quantities admitted by the network [%]", 100.0, g(r, "adm_total_pct"), 0.05)
    rec(G, "Table S8(a): hours in which the admitted quantity of a VPP falls short",
        0, None if r is None else sum(float(r[f"hours_short_{v}"]) for v in ("VPP1", "VPP2", "VPP3")), 0)
    rec(G, "Table S8(a): hours with a line at its rating", 24, g(r, "hours_line_binding"), 2)
    rec(G, "Table S8(a): lowest bus voltage [pu]", 0.961, g(r, "vmin"), 0.0005)
    cs = csv("ne_capscale.csv")
    for who, fac, nash, poa in [("all", 0.8, 20.81, 1.055), ("all", 0.6, 17.57, 1.011), ("all", 0.4, 12.09, 1.000),
                                ("VPP2", 0.8, 21.74, 1.056), ("VPP2", 0.6, 19.82, 1.022), ("VPP2", 0.4, 16.55, 1.013)]:
        r = row(cs, scaled=who, factor=fac)
        rec(G, f"Table S8(b): equilibrium absorption, bounds x{fac} ({who}) [GWh]", nash, g(r, "Nash_GWh"), 0.005)
        rec(G, f"Table S8(b): price of anarchy, bounds x{fac} ({who})", poa, g(r, "PoA"), 0.0005)


# ----------------------------------------------------------------------------------------- siting
def check_siting():
    G = "siting"
    bb = csv("siting_best_bus.csv")
    rec(G, "Sec. 2.4: bus ranked first with the 120 MW search bound", 11, g(row(bb, step=1), "best_bus"), 0)
    rec(G, "Sec. 2.4 / Table S3: selected bus (400 MW range, generator reactive limits)", 3, g(row(bb, step=3), "best_bus"), 0)
    s1 = csv("siting_bound120.csv")
    rec(G, "Sec. 2.4: candidates saturating at the 120 MW bound", 13, None if s1 is None else int((s1.lam >= 119).sum()), 0)
    rec(G, "Sec. 2.4: candidate buses", 24, None if s1 is None else len(s1), 0)
    sf = csv("siting_results.csv")
    rec(G, "Sec. 2.4: feasible candidate buses", 23, None if sf is None else len(sf), 0)
    rec(G, "Sec. 2.4: five leading buses", "3,2,5,11,9", None if sf is None else ",".join(str(int(b)) for b in sf.bus.head(5)), 0)
    for bus, vmin, lam, si in [(3, 0.962, 250, 0.791), (2, 0.963, 214, 0.736), (5, 0.961, 200, 0.693), (11, 0.963, 176, 0.675)]:
        r = row(sf, bus=bus)
        rec(G, f"Table S3: minimum voltage, bus {bus} [pu]", vmin, g(r, "vmin"), 0.0006)
        rec(G, f"Sec. 2.4 / Table S3: loadability margin, bus {bus} [MW]", lam, g(r, "lam"), 0.5)
        rec(G, f"Table S3: siting index, bus {bus}", si, g(r, "SI"), 0.0005)
    sn = csv("siting_snapshots.csv")
    for name, lam3 in [("median", 224), ("WF-9", 228)]:
        r = row(sn, snapshot=name)
        rec(G, f"Sec. 2.4: ordering of the five leading buses preserved at the {name} snapshot", "True", None if r is None else str(bool(r["ordering_preserved"])), 0)
        rec(G, f"Sec. 2.4: loadability margin of bus 3 at the {name} snapshot [MW]", lam3, g(r, "lambda_bus3"), 0.55)
    rec(G, "Sec. 2.4: total surplus of the median snapshot [MW]", 7.4, g(row(sn, snapshot="median"), "surplus_MW"), 0.05)
    for vf, lam3, order in [("0.88", 287, "3,2,5,11,9"), ("0.92", 196, "3,2,11,5,9")]:
        d = csv(f"siting_results_vfloor{vf}.csv")
        rec(G, f"Sec. 3.4 (iv): loadability margin of bus 3 at a threshold of {vf} pu [MW]", lam3, g(row(d, bus=3), "lam"), 0.55)
        rec(G, f"Sec. 3.4 (iv): five leading buses at a threshold of {vf} pu", order, None if d is None else ",".join(str(int(b)) for b in d.bus.head(5)), 0)
    ow = csv("objective_weights.csv")
    for crit, ent, cri in [("vmin", 0.16, 0.28), ("lam", 0.65, 0.51), ("loss", 0.18, 0.21)]:
        r = row(ow, criterion=crit)
        rec(G, f"Sec. 2.4: entropy weight of {crit}", ent, g(r, "w_entropy"), 0.005)
        rec(G, f"Sec. 2.4: CRITIC weight of {crit}", cri, g(r, "w_critic"), 0.005)
    r = None if ow is None else ow.iloc[0]
    rec(G, "Sec. 2.4: first-ranked bus under the eight weight sets", 3, g(r, "first_bus_judgment_sets"), 0)
    rec(G, "Sec. 2.4: five leading buses under the entropy weights", "3 2 5 11 9", None if r is None or "top5_entropy" not in r.index else str(r["top5_entropy"]), 0)
    rec(G, "Sec. 2.4: five leading buses under the CRITIC weights", "3 2 5 11 9", None if r is None or "top5_critic" not in r.index else str(r["top5_critic"]), 0)
    lf = csv("loss_factors.csv")
    r = None if lf is None else lf[lf["bus"] == 3].iloc[0]
    rec(G, "Sec. 3.3: losses added by the plant at bus 3, peak snapshot [MW]", 0.14, g(r, "dL_MW_peak"), 0.005)
    rec(G, "Sec. 3.3 / Eq. (10): loss factor of bus 3 [%]", 0.7, g(r, "LF_pct_peak"), 0.05)
    rec(G, "Sec. 3.3: marginal loss factor of bus 3 [%]", 1.3, g(r, "LF_marginal_pct"), 0.05)
    rec(G, "Sec. 3.3 / Table 6 / Eq. (14): delivered levelized cost at bus 3 [USD/kg]", 6.52, g(r, "LCOH_delivered_peak"), 0.005)
    rec(G, "Sec. 3.3: delivered levelized cost without wind injection [USD/kg]", 6.67, g(r, "LCOH_delivered_nowind"), 0.005)
    rec(G, "Sec. 3.3 / 3.4 (iv): delivered cost over the candidates, lowest [USD/kg]", 6.51, None if lf is None else lf.LCOH_delivered_peak.min(), 0.005)
    rec(G, "Sec. 3.3 / 3.4 (iv): delivered cost over the candidates, highest [USD/kg]", 7.37, None if lf is None else lf.LCOH_delivered_peak.max(), 0.005)
    rec(G, "Sec. 3.3: rank of bus 3 by losses among the candidates", 2, None if lf is None else float(lf.LF_pct_peak.rank()[lf.bus == 3].iloc[0]), 0)
    rec(G, "Sec. 3.3: rank correlation of the loss factor with the loadability margin", -0.92,
        None if lf is None else float(np.corrcoef(lf.LF_pct_peak.rank(), lf.lam.rank())[0, 1]), 0.005)


# ----------------------------------------------------------------------------------------- plant layer
def check_plant():
    G = "plant"
    bp = csv("battery_degradation_plant.csv")
    r = row(bp, c_su=1000, c_bat=62.5)
    rec(G, "Sec. 3.2 / Table 8: absorption of the plant at the operating point [GWh]", 32.02, g(r, "absorbed_GWh"), 0.005)
    rec(G, "Abstract / Table 8: hydrogen output [t/yr]", 634, g(r, "H2_t"), 0.5)
    rec(G, "Sec. 3.2 / Table 8: start-stops per year at the operating point", 143, g(r, "starts"), 0)
    rec(G, "Sec. 3.3 / Table 8: cycling cost of the plant battery [MUSD/yr]", 0.10, g(r, "cycling_cost_MUSD"), 0.005)
    rec(G, "Sec. 3.4 (vii): equivalent cycles per day of the plant battery", 0.22, g(r, "equiv_cycles_per_day"), 0.005)
    r = row(bp, c_su=1250, c_bat=62.5)
    rec(G, "Sec. 2.5 / Table 9: start-stops at exactly ten equivalent hours (1,250 USD)", 138, g(r, "starts"), 0)
    r = row(bp, c_su=0, c_bat=62.5)
    rec(G, "Sec. 2.5 / 3.4 (v): start-stops without a start penalty, battery wear priced", 313, g(r, "starts"), 0)
    r = row(bp, c_su=0, c_bat=0.0)
    rec(G, "Sec. 3.4 (vii): start-stops without a start penalty and with free cycling", 240, g(r, "starts"), 0)
    ss = csv("shutdown_sweep.csv")
    r = row(ss, ess=False, c_su=1000)
    rec(G, "Sec. 1 / 2.5: start-stops without the plant battery at the operating point", 198, g(r, "starts"), 0)
    r = row(ss, ess=False, c_su=0)
    rec(G, "Sec. 2.5: start-stops without a start penalty and without the battery", 267, g(r, "starts"), 0)
    for c_su, starts in [(250, 210), (4000, 100)]:
        r = row(ss, ess=True, c_su=c_su)
        rec(G, f"Sec. 3.4 (v): start-stops at a start penalty of {c_su} USD", starts, g(r, "starts"), 0)
    sc = csv("startup_cost_sensitivity.csv")
    if sc is not None:
        d = sc[sc.c_su.isin([250, 500, 1000, 2000, 4000])]
        net = d[[c for c in d.columns if c.startswith("net_position")]]
        rec(G, "Sec. 3.4 (v): levelized cost over the start-penalty range, lowest [USD/kg]", 6.42, d.LCOH_USD_kg.min(), 0.005)
        rec(G, "Sec. 3.4 (v): levelized cost over the start-penalty range, highest [USD/kg]", 6.72, d.LCOH_USD_kg.max(), 0.005)
        rec(G, "Sec. 3.4 (v): net position over the range and the capacity credits, lowest [MUSD/yr]", 2.4, float(net.min().min()), 0.05)
        rec(G, "Sec. 3.4 (v): net position over the range and the capacity credits, highest [MUSD/yr]", 5.1, float(net.max().max()), 0.05)
    else:
        rec(G, "Sec. 3.4 (v): levelized cost over the start-penalty range, lowest [USD/kg]", 6.42, None, 0.005)
    ec = csv("econ_summary.csv"); r = None if ec is None else ec.iloc[0]
    rec(G, "Abstract / Table 6: levelized cost of hydrogen [USD/kg]", 6.47, g(r, "LCOH_USD_kg"), 0.005)
    rec(G, "Sec. 3.3: curtailment avoided by the market layer with the VPP batteries [MUSD/yr]", 2.60, g(r, "curtailment_value_MUSD"), 0.005)
    rec(G, "Sec. 3.3: coincident relief of the market layer, 99.9th percentile [MW]", 12.3, g(r, "peak_relief_MW"), 0.05)
    bs = csv("benefit_stack.csv")
    for credit, defer, comb, net, pv in [("100%", 2.40, 5.44, 5.04, 57.7), ("50%", 1.20, 4.24, 3.84, 44.9), ("mean draw", 0.43, 3.47, 3.07, 36.8)]:
        r = row(bs, layer="plant", capacity_credit=credit)
        rec(G, f"Table 7: reinforcement deferred, credit {credit} [MUSD/yr]", defer, g(r, "reinforcement_deferred_MUSD"), 0.005)
        rec(G, f"Table 7: combined system benefit, credit {credit} [MUSD/yr]", comb, g(r, "combined_benefit_MUSD"), 0.005)
        rec(G, f"Table 7: net position, credit {credit} [MUSD/yr]", net, g(r, "net_position_MUSD"), 0.005)
        rec(G, f"Table 7: 20-year present value of the benefit, credit {credit} [MUSD]", pv, g(r, "PV20_benefit_MUSD"), 0.06)
    r = row(bs, layer="plant", capacity_credit="100%")
    rec(G, "Sec. 3.3 / Table 7: curtailment avoided [MUSD/yr]", 3.04, g(r, "curtailment_avoided_MUSD"), 0.005)
    rec(G, "Sec. 3.3: coincident peak relief of the plant [MW]", 20.0, g(r, "peak_relief_MW"), 0.05)
    rec(G, "Sec. 3.3 / Table 7: mean load of the plant [MW]", 3.66, g(r, "mean_draw_MW"), 0.005)
    rec(G, "Table 7: hydrogen-sales shortfall [MUSD/yr]", -0.30, g(r, "hydrogen_shortfall_MUSD"), 0.005)
    r = row(bs, layer="market", capacity_credit="100%")
    rec(G, "Sec. 3.3: deferral credited to the market layer [MUSD/yr]", 1.47, g(r, "reinforcement_deferred_MUSD"), 0.005)
    rec(G, "Sec. 3.3 / Table 8: combined benefit of the market layer [MUSD/yr]", 4.07, g(r, "combined_benefit_MUSD"), 0.005)
    rec(G, "Sec. 3.3 / Table 8: market layer net of VPP battery cycling [MUSD/yr]", 3.78, g(r, "net_position_MUSD"), 0.005)
    bm = csv("battery_degradation_market.csv")
    if bm is not None:
        m = bm[np.isclose(bm.c_bat, 62.5)]
        rec(G, "Sec. 3.1: VPP batteries, extra absorption at 62.5 USD/MWh [GWh]", 4.55, m.extra_absorbed_GWh.sum(), 0.01)
        rec(G, "Sec. 3.3 / 3.4 (vii): VPP batteries, cycling cost [MUSD/yr]", 0.28, m.cycling_cost_MUSD.sum(), 0.005)
        rec(G, "Sec. 3.4 (vii): largest VPP battery, equivalent cycles per day", 0.83, g(row(m, vpp="VPP2"), "equiv_cycles_per_day"), 0.005)
    else:
        rec(G, "Sec. 3.1: VPP batteries, extra absorption at 62.5 USD/MWh [GWh]", 4.55, None, 0.01)
    nu = csv("network_uc_bus3.csv")
    r = row(nu, c_su=1000, case="network-constrained"); u = row(nu, c_su=1000, case="unconstrained")
    rec(G, "Sec. 3.5: fall of absorption and hydrogen output under the delivered surplus [%]", 1.3,
        None if r is None or u is None else 100 * (1 - float(r["absorbed_GWh"]) / float(u["absorbed_GWh"])), 0.05)
    rec(G, "Sec. 3.5: levelized cost under the delivered surplus [USD/kg]", 6.55, g(r, "LCOH_USD_kg"), 0.005)
    rec(G, "Sec. 3.5: start-stops under the delivered surplus", 143, g(r, "starts"), 0)
    rec(G, "Sec. 3.5: absorption without network limits [GWh]", 32.02, g(u, "absorbed_GWh"), 0.005)
    # plant-rating sweep, Table 9 / S7
    for batt, panel in [("fixed", "Table 9 / S7(a)"), ("scaled", "Table S7(b)"), ("none", "Table S7(c)")]:
        pz = csv(f"plant_sizing_{batt}_paper.csv")
        if pz is None:
            rec(G, f"{panel}: plant-rating sweep", "present", None, 0); continue
        exp = {"fixed": dict(P20=dict(share=96, H2_t=632, starts=138, LCOH=6.49, net100=4.85, netk=2.89),
                             P5=dict(LCOH=4.90, share=48), P10=dict(share=74), P15=dict(H2_t=591, net100=4.67, netk=3.28, share=90),
                             P25=dict(H2_t=643, net100=4.72), P40=dict(LCOH=11.70), P50=dict(net100=1.06), starts=(112, 142)),
               "scaled": dict(P20=dict(H2_t=632, LCOH=6.49), P50=dict(net100=0.39), starts=(123, 145)),
               "none": dict(P20=dict(H2_t=577), P50=dict(net100=0.48), starts=(97, 266))}[batt]
        for key, vals in exp.items():
            if key == "starts":
                rec(G, f"{panel}: start-stops, lowest over 5-50 MW", vals[0], pz.starts.min(), 0)
                rec(G, f"{panel}: start-stops, highest over 5-50 MW", vals[1], pz.starts.max(), 0)
                continue
            r = row(pz, P=float(key[1:]))
            for col, v in vals.items():
                tol = {"share": 0.5, "H2_t": 0.5, "starts": 0, "LCOH": 0.005, "net100": 0.005, "netk": 0.005}[col]
                rec(G, f"{panel}: {col} at {key[1:]} MW", v, g(r, col), tol)


# ----------------------------------------------------------------------------------------- network layer
def check_network():
    G = "network"

    def s30(tag):
        d = csv(f"ieee30_opf_summary_{tag}.csv"); return None if d is None else d.iloc[0]
    r = s30("bus3_rating40")
    rec(G, "Abstract / Table 10: share of the benchmark delivered at bus 3 [%]", 98.8, None if r is None else 100 * float(r["share_of_bench"]), 0.05)
    rec(G, "Table 10: benchmark absorption [GWh]", 31.89, g(r, "bench_GWh"), 0.005)
    rec(G, "Table 10: delivered to the plant at bus 3 [GWh]", 31.52, g(r, "delivered_GWh"), 0.005)
    rec(G, "Table 10: curtailed, bus 3 [GWh]", 0.58, g(r, "curtailed_GWh"), 0.005)
    rec(G, "Table 10: surplus serving other load, bus 3 [GWh]", 1.19, g(r, "displaced_GWh"), 0.005)
    rec(G, "Table 10 / S6(c): hours with a line at its rating, bus 3", 238, g(r, "hours_line_binding"), 2)
    rec(G, "Sec. 3.5: highest loading of line 5-7 over the year [%]", 89.5, g(r, "max_load57"), 0.5)
    rec(G, "Sec. 3.5: base-case loading of line 5-7 rated 40 MVA [%]", 89, g(r, "base_load57"), 0.5)
    rec(G, "Table 10: lowest bus voltage, bus 3 [pu]", 0.961, g(r, "vmin"), 0.0005)
    rec(G, "Table 10: infeasible hours", 0, g(r, "infeasible"), 0)
    for tag, lab, v in [("bus3_rating40_freeV", "generator voltages adjustable", 100.0), ("bus3_rating40_pmax30_smin20", "battery charging up to 30 MW", 98.0),
                        ("bus3_rating40_ls0.5", "half the demand", 100.0), ("bus2_rating40", "bus 2", 98.9), ("bus5_rating40", "bus 5", 98.6),
                        ("bus11_rating40", "bus 11", 99.3), ("bus29_rating40", "bus 29", 62.7), ("bus3_redispatch", "least redispatch, 32 MVA kept", 88.4),
                        ("bus3_opf", "cost-minimising dispatch, 32 MVA kept", 39.6)]:
        r = s30(tag)
        rec(G, f"Sec. 3.5 / Table S6: share of the benchmark, {lab} [%]", v, None if r is None else 100 * float(r["share_of_bench"]), 0.05)
    r = s30("bus29_rating40"); rec(G, "Table S6(b): hours with a line at its rating, bus 29", 91, g(r, "hours_line_binding"), 2)
    for tag, lab, hours, draw in [("bus3_rating40", "line re-rated to 40 MVA", 238, 12.7), ("bus3_redispatch", "least redispatch", 1966, 4.9),
                                  ("bus3_opf", "cost-minimising dispatch", 3463, 2.8)]:
        r = s30(tag)
        rec(G, f"Table S6(c): hours with a line at its rating, {lab}", hours, g(r, "hours_line_binding"), 2)
        rec(G, f"Table S6(c): mean plant draw in those hours, {lab} [MW]", draw, g(r, "mean_delivered_when_binding_MW"), 0.05)


# ----------------------------------------------------------------------------------------- shared limit in the clearing
def check_shared():
    G = "shared"
    sm = csv("shared_limit_summary.csv")
    r0 = row(sm, case="own bus (no shared limit)")
    rec(G, "Table 11(d): equilibrium absorption at the own buses [GWh]", 22.77, g(r0, "absorbed_GWh"), 0.005)
    rec(G, "Table 11(d): optimum at the own buses [GWh]", 28.72, g(r0, "SO_same_GWh"), 0.005)
    rec(G, "Table 11(d): price of anarchy at the own buses", 1.094, g(r0, "PoA_same_limit"), 0.0005)
    rec(G, "Table S8 (note): welfare without the limit at equilibrium [MUSD/yr]", 2.22, g(r0, "welfare_MUSD"), 0.005)
    rec(G, "Table S8 (note): welfare without the limit at the optimum [MUSD/yr]", 2.43, g(r0, "welfare_SO_same_MUSD"), 0.005)
    rec(G, "Sec. 2.3: (a - c)/(2b), capacity below which competition loses no welfare [MW]", 8.18, g(r0, "Q_mono_MW"), 0.005)
    # sweep of the shared capacity, Table S8(d)
    sw = csv("shared_limit_sweep.csv")
    swe = {2: (6.57, 6.57, 1.000, 0, 2941), 4: (11.95, 11.95, 1.000, 0, 2445), 6: (16.48, 16.48, 1.000, 0, 2017), 8: (20.21, 20.21, 1.000, 0, 1691),
           8.1757: (20.50, 20.50, 1.000, 0, 1667), 9: (21.29, 21.83, 1.016, 713, 840), 10: (22.04, 23.33, 1.034, 791, 646),
           12: (22.75, 25.97, 1.070, 739, 111), 14: (22.77, 27.45, 1.088, 644, 0), 16: (22.77, 28.56, 1.094, 469, 0), 18: (22.77, 28.72, 1.094, 0, 0)}
    for C, (ne, so, poa, h2, h3) in swe.items():
        r = None if sw is None else (sw[np.isclose(sw.C_MW, C, atol=1e-3)].iloc[0] if np.isclose(sw.C_MW, C, atol=1e-3).any() else None)
        lab = f"{C:g} MW" if C != 8.1757 else "8.18 MW"
        rec(G, f"Table S8(d): equilibrium absorption at C = {lab} [GWh]", ne, g(r, "absorbed_GWh"), 0.005)
        rec(G, f"Table S8(d): optimum under the limit at C = {lab} [GWh]", so, g(r, "SO_same_GWh"), 0.005)
        rec(G, f"Table S8(d): price of anarchy at C = {lab}", poa, g(r, "PoA_same_limit"), 0.0005)
        rec(G, f"Table S8(d): hours in regime (ii) at C = {lab}", h2, g(r, "hours_R2"), 2)
        rec(G, f"Table S8(d): hours in regime (iii) at C = {lab}", h3, g(r, "hours_R3"), 2)
    rec(G, "Supplementary S8: the price of anarchy never exceeds that of the game without the limit (largest of the sweep)", 1.094,
        None if sw is None else float(sw.PoA_same_limit.max()), 0.0005)


# ----------------------------------------------------------------------------------------- report
GROUPS = {"market": check_market, "siting": check_siting, "plant": check_plant, "network": check_network, "shared": check_shared}


def main():
    global WORK
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", metavar="DIR", help="folder with the summary files (default: results/)")
    ap.add_argument("--strict", action="store_true", help="a missing file counts as a failure")
    ap.add_argument("--group", nargs="*", choices=list(GROUPS), help="subset of check groups")
    a = ap.parse_args()
    if a.results:
        WORK = str(Path(a.results).resolve())
    print(f"checking {WORK}")
    for gname in (a.group or GROUPS):
        GROUPS[gname]()
    w = max(len(r[1]) for r in RESULTS_LIST)
    print(f'{"status":8s} {"check":{w}s}  {"paper":>12s}  {"found":>12s}  tol')
    last = None
    for grp, lab, exp, obs, tol, st in RESULTS_LIST:
        if grp != last:
            print(f"--- {grp}"); last = grp
        o = "-" if obs is None else (obs if isinstance(obs, str) else f"{obs:.4g}")
        e = exp if isinstance(exp, str) else f"{exp:.4g}"
        print(f"{st:8s} {lab:{w}s}  {e:>12s}  {o:>12s}  {tol}")
    n = {s: sum(1 for r in RESULTS_LIST if r[5] == s) for s in ("PASS", "FAIL", "MISSING")}
    print(f'\n{n["PASS"]} passed, {n["FAIL"]} failed, {n["MISSING"]} missing (of {len(RESULTS_LIST)} checks)')
    bad = n["FAIL"] + (n["MISSING"] if a.strict else 0)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
