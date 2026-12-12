"""
03_market_game.py — hourly Cournot game of the three VPPs (Sections 2.3 and 3.1, Fig. 5, Tables 8 and 11(a))
=============================================================================================================
Market layer.
  DSO      : announces the surplus S_k(t) of each VPP and a flexibility price that falls with the
             total absorbed quantity,  pi_t = a - b Q_t   (Eq. 2)
  VPPs     : three VPPs, each with wind sites, an electrolyzer and a battery. Each chooses its absorption
             q_k(t) within 0 <= q_k <= min{S_k(t), rating_k}; non-cooperative game, Nash equilibrium by
             best-response iteration (Eq. 3).
  Benchmark: the social optimum on the same feasible set (Eq. 4); price of anarchy = W_SO / W_NE.
  Sharing  : Shapley value of the cooperative welfare among the three VPPs.
  Storage  : daily mixed-integer program per VPP (Eqs. 6-8): the battery charges surplus that the
             electrolyzer does not take and discharges into the electrolyzer's headroom. Solved for the
             equilibrium and, on the same feasible set, for the social optimum (Table 11(a)).
  Two-stage: day-ahead plan of VPP1 on the forecast of 02_forecast.py against real-time redispatch on the
             metered surplus.

Inputs : profiles.npz (01_prepare_data.py, 02_forecast.py)
Outputs: game_results.csv, game_hourly.npz, shapley.csv, ess_value.csv, twostage.csv
Run time: about 1 min (2,190 small mixed-integer programs).
"""

import argparse
import math
import sys
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
import pulp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vppgh.case import A_CURT, B_SLOPE, ETA_ESS, MC, SEC, V_H2, VPPS  # noqa: E402
from vppgh.paths import OUT  # noqa: E402

ETA_C = ETA_D = ETA_ESS


def nash_equilibrium(a, b, mc, qmax, iters=200, tol=1e-8):
    """Best-response iteration of the n-player Cournot game, all hours at once (Eq. 3)."""
    q = {v: 0.5 * qmax[v] for v in qmax}
    for _ in range(iters):
        delta = 0.0
        for v in qmax:
            Q_other = sum(q[u] for u in qmax if u != v)
            br = (a - b * Q_other - mc) / (2 * b)
            br = np.clip(br, 0, qmax[v])
            delta = max(delta, np.abs(br - q[v]).max())
            q[v] = br
        if delta < tol:
            break
    return q


def ess_daily_lp(sur, qel, cfg):
    """Battery schedule of one VPP and one day (Eqs. 6-8). sur: surplus, qel: electrolyzer absorption [MW].
    Returns (energy discharged into the electrolyzer, energy charged) [MWh]."""
    n = len(sur)
    head = np.maximum(cfg["el_mw"] - qel, 0)  # electrolyzer headroom
    spill = np.maximum(sur - qel, 0)  # surplus left after the game
    m = pulp.LpProblem("ess", pulp.LpMaximize)
    ch = [pulp.LpVariable(f"c{t}", 0, min(cfg["ess_p"], spill[t])) for t in range(n)]
    ds = [pulp.LpVariable(f"d{t}", 0, min(cfg["ess_p"], head[t])) for t in range(n)]
    soc = [pulp.LpVariable(f"s{t}", 0, cfg["ess_e"]) for t in range(n)]
    m += pulp.lpSum(ds)  # maximize the shifted absorption
    for t in range(n):
        prev = soc[t - 1] if t else 0.5 * cfg["ess_e"]
        m += soc[t] == prev + ETA_C * ch[t] - ds[t] / ETA_D
        u = pulp.LpVariable(f"u{t}", cat="Binary")  # no simultaneous charging and discharging
        m += ch[t] <= cfg["ess_p"] * u
        m += ds[t] <= cfg["ess_p"] * (1 - u)
    m += soc[n - 1] >= 0.5 * cfg["ess_e"]
    m.solve(pulp.PULP_CBC_CMD(msg=0))
    return sum(v.value() for v in ds), sum(v.value() for v in ch)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=int, default=0, help="battery schedules for the first N days only (test run)")
    a = ap.parse_args()

    d = np.load(f"{OUT}/profiles.npz")
    T = len(d["W_WF-14a"])
    print(f"T = {T} hours")
    S = {v: sum(d[f"S_{w}"] for w in VPPS[v]["sites"]) for v in VPPS}  # surplus per VPP [MW]
    S_tot = sum(S.values())
    print(f"SEC={SEC:.1f} kWh/kg, hydrogen value={V_H2:.1f} USD/MWh, net marginal cost={MC:+.1f} USD/MWh")

    names = list(VPPS)
    QMAX = {v: np.minimum(VPPS[v]["el_mw"], S[v]) for v in names}  # hourly bound of each VPP

    # ---------------------------------------------------------------------
    # (1) Hourly Cournot game: pi_t(Q) = a_t - b Q, a_t = a in the hours with surplus
    # ---------------------------------------------------------------------
    a_t = np.where(S_tot > 1e-6, A_CURT, 0.0)
    q_ne = nash_equilibrium(a_t, B_SLOPE, MC, QMAX)
    Q_ne = sum(q_ne.values())

    # Social optimum: max of the area under the price minus the cost, subject to the same bounds.
    # Price equals cost at Q* = (a - c)/b; allocated in proportion to the bounds (equal marginal cost).
    Qstar_unc = np.clip((a_t - MC) / B_SLOPE, 0, None)
    cap_tot = sum(QMAX[v] for v in names)
    Q_so = np.minimum(Qstar_unc, cap_tot)
    q_so = {v: np.where(cap_tot > 0, QMAX[v] / np.maximum(cap_tot, 1e-9) * Q_so, 0.0) for v in names}

    def welfare(Q):
        return a_t * Q - 0.5 * B_SLOPE * Q**2 - MC * Q

    def vpp_profit(qs):
        Q = sum(qs.values())
        pi = a_t - B_SLOPE * Q
        return {v: ((pi - MC) * qs[v]).sum() for v in qs}

    W_ne, W_so = welfare(Q_ne).sum(), welfare(Q_so).sum()
    prof_ne, prof_so = vpp_profit(q_ne), vpp_profit(q_so)

    res = dict(
        surplus_GWh=S_tot.sum() / 1e3,
        absorbed_NE_GWh=Q_ne.sum() / 1e3,
        absorbed_SO_GWh=Q_so.sum() / 1e3,
        H2_NE_t=Q_ne.sum() * 1e3 / SEC / 1e3,  # tonnes
        H2_SO_t=Q_so.sum() * 1e3 / SEC / 1e3,
        welfare_NE_MUSD=W_ne / 1e6,
        welfare_SO_MUSD=W_so / 1e6,
        PoA=W_so / max(W_ne, 1e-9),
    )
    print("\n--- Game results (electrolyzers only, no batteries) ---")
    for k, v in res.items():
        print(f"{k:22s} {v:10.3f}")
    # share of the surplus hours in which the availability bound of every VPP with surplus binds (Table 11)
    sh = S_tot > 1e-6
    allb = np.all(
        [((q_ne[v] >= QMAX[v] - 1e-6) & (S[v] <= VPPS[v]["el_mw"] + 1e-6)) | ~(S[v] > 1e-6) for v in names], 0
    )
    res["hours_all_bounds_binding_pct"] = 100 * allb[sh].mean()

    # ---------------------------------------------------------------------
    # (2) Shapley value of the cooperative welfare among the three VPPs
    # ---------------------------------------------------------------------
    def coalition_welfare(members):
        cap = sum(QMAX[v] for v in members) if members else 0.0
        Q = np.minimum(Qstar_unc, cap) if members else np.zeros(T)
        return welfare(Q).sum()

    shap = {v: 0.0 for v in names}
    for perm in permutations(names):
        prev = 0.0
        coal = []
        for v in perm:
            coal.append(v)
            w = coalition_welfare(coal)
            shap[v] += w - prev
            prev = w
    n_perm = math.factorial(len(names))
    shap = {v: shap[v] / n_perm for v in shap}
    pd.DataFrame(
        [
            dict(vpp=v, shapley_MUSD=shap[v] / 1e6, nash_profit_MUSD=prof_ne[v] / 1e6, so_profit_MUSD=prof_so[v] / 1e6)
            for v in names
        ]
    ).to_csv(f"{OUT}/shapley.csv", index=False)
    print("\nShapley allocation (MUSD):", {v: round(shap[v] / 1e6, 3) for v in names})

    # ---------------------------------------------------------------------
    # (3) Batteries of the VPPs: extra absorption on top of the equilibrium and of the social optimum
    # ---------------------------------------------------------------------
    ndays = a.days or T // 24

    def battery_extra(qs):
        extra = {}
        for v in names:
            tot_d = 0.0
            sur_v, q_v = S[v], qs[v]
            for day in range(ndays):
                sl = slice(24 * day, 24 * day + 24)
                if sur_v[sl].sum() < 0.5:  # day without surplus
                    continue
                dsch, _ = ess_daily_lp(sur_v[sl], q_v[sl], VPPS[v])
                tot_d += dsch
            extra[v] = tot_d
        return extra

    extra = battery_extra(q_ne)
    for v in names:
        print(f"{v}: extra absorption through the battery = {extra[v]/1e3:.2f} GWh/yr")
    pd.DataFrame([dict(vpp=v, extra_GWh=extra[v] / 1e3, extra_H2_t=extra[v] * 1e3 / SEC / 1e3) for v in names]).to_csv(
        f"{OUT}/ess_value.csv", index=False
    )
    extra_so = battery_extra(q_so)  # same feasible set, coordinated dispatch (Table 11(a))

    # ---------------------------------------------------------------------
    # (4) Two-stage (day-ahead forecast, real-time recourse) for VPP1
    # ---------------------------------------------------------------------
    S_fc = d["S_WF-21_fc"]
    q_da = np.minimum(VPPS["VPP1"]["el_mw"], S_fc)  # day-ahead plan
    q_rt = np.minimum(VPPS["VPP1"]["el_mw"], S["VPP1"])  # real-time redispatch on the metered surplus
    q_da_only = np.minimum(q_da, S["VPP1"])  # part of the plan that can be executed
    two = dict(
        DA_plan_GWh=q_da.sum() / 1e3,
        DA_executed_GWh=q_da_only.sum() / 1e3,
        RT_redispatch_GWh=q_rt.sum() / 1e3,
        RT_gain_GWh=(q_rt - q_da_only).sum() / 1e3,
        RT_gain_pct=100 * (q_rt - q_da_only).sum() / max(q_rt.sum(), 1e-9),
    )
    pd.DataFrame([two]).to_csv(f"{OUT}/twostage.csv", index=False)
    print("\nTwo-stage (VPP1):", {k: round(v, 2) for k, v in two.items()})

    # ---------------------------------------------------------------------
    # hourly trajectories and summary
    # ---------------------------------------------------------------------
    np.savez(
        f"{OUT}/game_hourly.npz",
        S_tot=S_tot,
        Q_ne=Q_ne,
        Q_so=Q_so,
        **{f"q_{v}": q_ne[v] for v in names},
        **{f"S_{v}": S[v] for v in names},
    )
    res.update({f"extra_{v}_GWh": extra[v] / 1e3 for v in names})
    res["absorbed_NE_ESS_GWh"] = res["absorbed_NE_GWh"] + sum(extra.values()) / 1e3
    res["H2_NE_ESS_t"] = res["absorbed_NE_ESS_GWh"] * 1e6 / SEC / 1e3
    res["absorbed_SO_ESS_GWh"] = res["absorbed_SO_GWh"] + sum(extra_so.values()) / 1e3
    for v in names:  # surplus of each VPP (Table 4)
        res[f"surplus_{v}_GWh"] = S[v].sum() / 1e3
    pd.DataFrame([res]).to_csv(f"{OUT}/game_results.csv", index=False)
    print(
        f"\nabsorption [GWh]: Nash {res['absorbed_NE_GWh']:.2f} | Nash + batteries {res['absorbed_NE_ESS_GWh']:.2f} | "
        f"optimum {res['absorbed_SO_GWh']:.2f} | optimum + batteries {res['absorbed_SO_ESS_GWh']:.2f}"
    )
    print(
        f"gap to the optimum: {res['absorbed_SO_GWh'] - res['absorbed_NE_GWh']:.2f} GWh without, "
        f"{res['absorbed_SO_ESS_GWh'] - res['absorbed_NE_ESS_GWh']:.2f} GWh with batteries"
    )
    print("game_results.csv written.")


if __name__ == "__main__":
    main()
