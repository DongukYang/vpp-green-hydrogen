"""
04_shared_limit_game.py — the equilibrium under network limits (Sections 2.3 and 3.5; Tables 11(d), S8)
========================================================================================================
Part A (--part own): the equilibrium at the VPPs' own buses, IEEE 30-bus network.
  (a) Hourly AC optimal power flow on the feasible base case (line 5-7 rated 40 MVA) with the surplus of
      each VPP as a curtailable injection at its bus and its equilibrium absorption q_k(t) of
      03_market_game.py as a controllable load 0..q_k(t) at the same bus. If the network admits the
      equilibrium quantity in every hour, the feasible set of each VPP is {0 <= q_k <= min(rating_k,
      S_k(t))}, and the equilibrium and the price of anarchy are those of the game.   Table S8(a)
  (b) Sensitivity: the bounds of all three VPPs, or only that of VPP2 (the largest), multiplied by 0.8,
      0.6 and 0.4; the game is then solved again.   Table S8(b)

Part B (--part shared): the clearing with a shared limit of capacity C.
  When the electrolyzers of the three VPPs are supplied through one network element, every megawatt that
  any VPP absorbs loads that element equally, and its capacity C [MW] limits their total.
  (a) Hourly game with the shared limit, Eq. (5):
          max_{q_k} (a - b Q - c) q_k   s.t.  0 <= q_k <= u_k(t),  sum_k q_k <= C,   u_k(t) = min{S_k(t), rating_k}.
      A generalized Nash equilibrium problem, cleared at the variational equilibrium, in which the limit
      carries one multiplier mu(t) common to all VPPs:
          q_k = min{u_k, r},   sum_k q_k = C,   mu = a - c - b (C + r)        when the limit binds,
      and the equilibrium of the game otherwise. Benchmark: the social optimum under the same limit,
      Q_S(C) = min{(a - c)/b, sum_k u_k, C}. Regimes of Proposition 1, per hour:
          (i)   C >= Q_S        nothing changes
          (ii)  Q_N < C < Q_S   only the optimum falls
          (iii) C <= Q_N        every generalized equilibrium absorbs exactly C (price of anarchy of the hour = 1)
      Two other access rules for comparison: capacity allotted in advance in proportion to the bounds,
      and a proportional cut of the unconstrained bids.
  (b) Reference without a shared limit, every VPP at its own bus: column "Own buses" of Table 11(d).
  (c) Sweep of C from 1 to 20 MW, Table S8(d).
  (d) --capacity C [C ...]: the game at the given capacities in detail (regimes, multiplier, the two other
      access rules, hourly quantities). No capacity is set here: those of the other columns of Table 11(d)
      and of Supplementary Table S8(c) result from an AC power flow of a distribution network that is not
      part of this repository.

Inputs : profiles.npz, game_hourly.npz (01, 03)
Outputs: ne_deliverability_hourly.csv, ne_deliverability_summary.csv, ne_capscale.csv              (part A)
         shared_limit_summary.csv, shared_limit_sweep.csv [, shared_limit_hourly_C<capacity>.csv]  (part B)
Run time: part A about 18 min (--hours N limits its optimal power flows to the first N surplus hours),
part B a few seconds.  --selftest runs only the solver checks of part B.
"""

import argparse
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pandapower as pp
import pandapower.networks as pn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vppgh import ieee30  # noqa: E402
from vppgh.case import A_CURT as A, B_SLOPE as B, MC, NAMES, VPP_BUS, VPP_SITES, VPPS  # noqa: E402
from vppgh.paths import OUT  # noqa: E402

warnings.filterwarnings("ignore")

QBAR = np.array([VPPS[n]["el_mw"] for n in NAMES])  # electrolyzer ratings [MW]
Q_MONO = (A - MC) / (2 * B)  # quantity one unbounded VPP would absorb alone
Q_COMP = (A - MC) / B  # quantity at which the price equals the cost


# ------------------------------------------------------------------ game
def welfare(Q):
    return A * Q - 0.5 * B * Q**2 - MC * Q


def nash_box(u, shift=0.0):
    """Gauss-Seidel projected best response (u: 3 x T bounds).  shift: a common multiplier [USD/MWh]."""
    q = 0.5 * u
    for _ in range(400):
        d = 0.0
        for k in range(3):
            br = np.clip((A - MC - shift - B * (q.sum(0) - q[k])) / (2 * B), 0.0, u[k])
            d = max(d, float(np.abs(br - q[k]).max()))
            q[k] = br
        if d < 1e-11:
            break
    return q


def waterfill(u, C):
    """Level r with sum_k min(u_k, r) = C (per hour; meaningful where sum_k u_k > C)."""
    us = np.sort(u, axis=0)
    n, T = u.shape
    C = np.broadcast_to(np.asarray(C, float), (T,))
    r = np.zeros(T)
    done = np.zeros(T, bool)
    cum = np.zeros(T)
    for j in range(n):
        rj = (C - cum) / (n - j)
        hit = (~done) & (rj <= us[j] + 1e-12)
        r = np.where(hit, rj, r)
        done |= hit
        cum = cum + us[j]
    return np.where(done, r, us[-1])


def variational(u, C):
    """Variational equilibrium of the game with the shared limit sum q <= C.  Returns q (3 x T), mu (T), q_box."""
    q0 = nash_box(u)
    bind = q0.sum(0) > C + 1e-9
    r = waterfill(u, C)
    q = np.where(bind, np.minimum(u, r), q0)
    mu = np.where(bind, A - MC - B * (C + r), 0.0)
    return q, mu, q0


def variational_bisection(u, C, iters=70):
    """Independent solver: bisection on the common multiplier over the best-response solver (check only)."""
    q0 = nash_box(u)
    bind = q0.sum(0) > C + 1e-9
    lo = np.zeros(u.shape[1])
    hi = np.full(u.shape[1], A - MC)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        over = nash_box(u, mid).sum(0) > C
        lo = np.where(over, mid, lo)
        hi = np.where(over, hi, mid)
    mu = np.where(bind, hi, 0.0)
    return nash_box(u, mu), mu


def is_gne(q, u, C, tol=1e-6):
    """Is the allocation q a generalized Nash equilibrium of the game with the limit?  (per hour)"""
    Q = q.sum(0)
    slack = Q < C - tol
    room = np.minimum(u, C - (Q - q))  # upper end of each VPP's feasible interval
    br = np.clip((A - MC - B * (Q - q)) / (2 * B), 0.0, room)  # best response within the interval
    return np.all(np.abs(br - q) <= 1e-5, axis=0), slack


def annual(q, u, C, sh):
    """Annual figures of an allocation q under the limit C (sums over the surplus hours sh)."""
    Q = q.sum(0)
    Qs_free = np.minimum(Q_COMP, u.sum(0))
    Qs = np.minimum(Qs_free, C)
    pi = A - B * Q
    return dict(
        absorbed_GWh=Q[sh].sum() / 1e3,
        SO_same_GWh=Qs[sh].sum() / 1e3,
        SO_free_GWh=Qs_free[sh].sum() / 1e3,
        welfare_MUSD=welfare(Q)[sh].sum() / 1e6,
        welfare_SO_same_MUSD=welfare(Qs)[sh].sum() / 1e6,
        welfare_SO_free_MUSD=welfare(Qs_free)[sh].sum() / 1e6,
        PoA_same_limit=welfare(Qs)[sh].sum() / welfare(Q)[sh].sum(),
        ratio_to_optimum_without_limit=welfare(Qs_free)[sh].sum() / welfare(Q)[sh].sum(),
        **{f"q_{n}_GWh": q[i][sh].sum() / 1e3 for i, n in enumerate(NAMES)},
        **{f"profit_{n}_MUSD": ((pi - MC) * q[i])[sh].sum() / 1e6 for i, n in enumerate(NAMES)},
    )


def vpp_surplus():
    """Surplus per VPP [MW], 3 x T."""
    m = np.load(os.path.join(OUT, "profiles.npz"))
    return np.vstack([sum(m["S_" + s] for s in VPP_SITES[n]) for n in NAMES])


# ================================================================== part A: own buses, IEEE 30-bus network
def bound_scaling(u, factors, who):
    """Game with the bounds of all VPPs ('all') or of VPP2 only scaled by each factor."""
    rows = []
    for f in factors:
        uf = u * f if who == "all" else u * np.array([1.0, f, 1.0])[:, None]
        sh = uf.sum(0) > 1e-9
        q = nash_box(uf)
        Q = q.sum(0)
        Qs = np.minimum(uf.sum(0), Q_COMP)
        Wne, Wso = welfare(Q)[sh].sum(), welfare(Qs)[sh].sum()
        rows.append(
            dict(
                scaled=who,
                factor=f,
                Nash_GWh=Q[sh].sum() / 1e3,
                SO_GWh=Qs[sh].sum() / 1e3,
                PoA=Wso / Wne,
                welfare_NE_MUSD=Wne / 1e6,
                welfare_SO_MUSD=Wso / 1e6,
                **{f"q_{n}_GWh": q[i][sh].sum() / 1e3 for i, n in enumerate(NAMES)},
            )
        )
    return rows


def own_buses(a):
    g = np.load(os.path.join(OUT, "game_hourly.npz"))
    Sk = vpp_surplus()
    S = {n: Sk[i] for i, n in enumerate(NAMES)}
    q = {k: g[f"q_{k}"] for k in VPP_BUS}
    S_pool = sum(S.values())
    # ---- (b) feasible-set sensitivity (cheap)
    u = np.minimum(Sk, QBAR[:, None])
    cs = pd.DataFrame(bound_scaling(u, [1.0, 0.8, 0.6, 0.4], "all") + bound_scaling(u, [0.8, 0.6, 0.4], "VPP2"))
    cs.to_csv(os.path.join(OUT, "ne_capscale.csv"), index=False)
    print(cs.round(3).to_string(index=False), flush=True)
    # ---- (a) hourly AC OPF with the equilibrium quantities at the VPP buses
    base, p_gen, p0, vm_gen, vs = ieee30.feasible_base("rating", a.rating57)
    net = pn.case30()
    net.line.at[ieee30.LINE57, "max_i_ka"] = base.line.max_i_ka.at[ieee30.LINE57]
    ieee30.fix_dispatch(net, p_gen, vm_gen, vs, p0)
    sg, ld = {}, {}
    for k, b in VPP_BUS.items():
        sg[k] = pp.create_sgen(
            net,
            bus=b,
            p_mw=0.0,
            q_mvar=0.0,
            min_p_mw=0.0,
            max_p_mw=0.0,
            min_q_mvar=0.0,
            max_q_mvar=0.0,
            controllable=True,
            name=f"wind_{k}",
        )
        pp.create_poly_cost(net, sg[k], "sgen", cp1_eur_per_mw=0.0)
        ld[k] = pp.create_load(
            net,
            bus=b,
            p_mw=0.0,
            q_mvar=0.0,
            min_p_mw=0.0,
            max_p_mw=0.0,
            min_q_mvar=0.0,
            max_q_mvar=0.0,
            controllable=True,
            name=f"EL_{k}",
        )
        pp.create_poly_cost(net, ld[k], "load", cp1_eur_per_mw=-1.0)
    hrs = np.where(S_pool > 1e-9)[0]
    if a.hours:
        hrs = hrs[: a.hours]
    print(
        f"[own buses] {len(hrs)} surplus hours; equilibrium absorption {sum(q[k].sum() for k in q)/1e3:.2f} GWh",
        flush=True,
    )
    rows = []
    t0 = time.time()
    for i, t in enumerate(hrs):
        for k, b in VPP_BUS.items():
            net.sgen.at[sg[k], "max_p_mw"] = max(float(S[k][t]), 0.0)
            net.load.at[ld[k], "max_p_mw"] = max(float(q[k][t]), 0.0)
            net.load.at[ld[k], "max_q_mvar"] = 0.1 * max(float(q[k][t]), 0.0)
        ok = True
        try:
            pp.runopp(net, verbose=False, init="pf", numba=False)
        except Exception:
            try:
                pp.runopp(net, verbose=False, init="flat", numba=False)
            except Exception:
                ok = False
        if not ok:
            rows.append(dict(hour=int(t), ok=0))
            continue
        L = net.res_line.loading_percent.values
        r = dict(
            hour=int(t),
            ok=1,
            vmin=float(net.res_bus.vm_pu.min()),
            vmax=float(net.res_bus.vm_pu.max()),
            max_loading=float(L.max()),
            n_binding=int((L >= 99.9).sum()),
            import_=float(net.res_ext_grid.p_mw.iloc[0]),
        )
        for k in VPP_BUS:
            r[f"q_ne_{k}"] = float(q[k][t])
            r[f"q_adm_{k}"] = float(net.res_load.p_mw.at[ld[k]])
            r[f"S_{k}"] = float(S[k][t])
            r[f"used_{k}"] = float(net.res_sgen.p_mw.at[sg[k]])
        rows.append(r)
        if i % 250 == 0:
            print(f"  {i}/{len(hrs)} {time.time()-t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "ne_deliverability_hourly.csv"), index=False)
    ok = df.ok == 1
    summ = dict(hours=len(df), infeasible=int((~ok).sum()))
    for k in VPP_BUS:
        summ[f"ne_{k}_GWh"] = df[f"q_ne_{k}"].sum() / 1e3
        summ[f"adm_{k}_pct"] = (
            100 * df[f"q_adm_{k}"][ok].sum() / df[f"q_ne_{k}"].sum() if df[f"q_ne_{k}"].sum() > 1e-6 else None
        )
        summ[f"hours_short_{k}"] = int(((df[f"q_ne_{k}"] - df[f"q_adm_{k}"]) > 1e-3)[ok].sum())
    summ["adm_total_pct"] = (
        100 * sum(df[f"q_adm_{k}"][ok].sum() for k in VPP_BUS) / sum(df[f"q_ne_{k}"].sum() for k in VPP_BUS)
    )
    summ["hours_line_binding"] = int((df.n_binding[ok] > 0).sum())
    summ["vmin"] = float(df.vmin[ok].min())
    summ["vmax"] = float(df.vmax[ok].max())
    summ["residual_curtailed_GWh"] = float(
        sum((df[f"S_{k}"] - df[f"used_{k}"])[ok].sum() for k in VPP_BUS) / 1e3
    )  # surplus neither absorbed nor exportable
    pd.DataFrame([summ]).to_csv(os.path.join(OUT, "ne_deliverability_summary.csv"), index=False)
    for k2, v in summ.items():
        print(f"  {k2:28s} {v}")


# ================================================================== part B: shared limit of capacity C
def selftest(u, sh):
    for C in (2.0, 5.0, 8.0, 9.0, 12.0, 16.0):
        q, mu, q0 = variational(u, C)
        q2, mu2 = variational_bisection(u, C)
        assert np.abs(q - q2)[:, sh].max() < 1e-6 and np.abs(mu - mu2)[sh].max() < 1e-5, C
        ok, slack = is_gne(q, u, C)
        assert ok[sh].all(), C
        assert (q.sum(0)[sh] <= C + 1e-9).all() and (mu[sh] >= -1e-9).all()
    uu = np.array([[8.0], [12.0], [6.0]])  # worked example: bounds (8, 12, 6), C = 9
    q, mu, q0 = variational(uu, 9.0)
    assert (
        np.allclose(q0[:, 0], (A - MC) / (4 * B), atol=1e-6)
        and np.allclose(q[:, 0], 3.0)
        and abs(mu[0] - (A - MC - 96.0)) < 1e-9
    )
    print(
        "[shared limit] self-test passed: closed form = bisection on the multiplier; every variational equilibrium is a generalized equilibrium"
    )


def shared_limit(a):
    S = vpp_surplus()
    u = np.minimum(S, QBAR[:, None])
    sh = S.sum(0) > 1e-9
    T = int(sh.sum())
    selftest(u, sh)
    if a.selftest:
        return

    # ---- reference: every VPP at its own bus, no shared limit (must equal 03_market_game.py)
    q_own = nash_box(u)
    gp = os.path.join(OUT, "game_hourly.npz")
    if os.path.exists(gp):
        g = np.load(gp)
        dq = max(float(np.abs(g["q_" + n] - q_own[i]).max()) for i, n in enumerate(NAMES))
        print(
            f"[shared limit] own-bus equilibrium against 03_market_game.py (game_hourly.npz): max difference {dq:.2e} MW"
        )
        assert dq < 1e-6
    QN, QS = q_own.sum(0), np.minimum(Q_COMP, u.sum(0))
    rows = [
        dict(
            case="own bus (no shared limit)",
            C_MW=np.nan,
            hours=T,
            hours_R1=T,
            hours_R2=0,
            hours_R3=0,
            **annual(q_own, u, np.inf, sh),
        )
    ]
    print(
        f"[shared limit] own bus: Nash {rows[0]['absorbed_GWh']:.2f} GWh, optimum {rows[0]['SO_same_GWh']:.2f} GWh, PoA {rows[0]['PoA_same_limit']:.4f}; "
        f"(a-c)/b = {Q_COMP:.3f} MW, (a-c)/(2b) = {Q_MONO:.3f} MW"
    )

    # ---- cases with the electrolyzers behind a shared element, at the capacities given by --capacity
    cases = [(f"C = {c:g} MW", c) for c in a.capacity or []]
    hrs = np.where(sh)[0]
    for tag, C in cases:
        q, mu, _ = variational(u, C)
        ok, _ = is_gne(q, u, C)
        assert ok[sh].all()
        r1 = sh & (C >= QS - 1e-9)
        r3 = sh & (C <= QN + 1e-9) & ~r1
        r2 = sh & ~r1 & ~r3  # regimes (i), (iii), (ii)
        row = dict(
            case=tag,
            C_MW=C,
            hours=T,
            hours_R1=int(r1.sum()),
            hours_R2=int(r2.sum()),
            hours_R3=int(r3.sum()),
            **annual(q, u, C, sh),
        )
        bind = sh & (mu > 1e-9)
        row.update(
            unconstrained_overload_hours=int(
                (sh & (QN > C + 1e-9)).sum()
            ),  # hours in which the equilibrium of the game exceeds C
            unconstrained_max_total_MW=float(QN[sh].max()),
            hours_binding=int(bind.sum()),
            mu_mean_binding=float(mu[bind].mean()) if bind.any() else 0.0,
            mu_sum_USD_per_kW_yr=float(mu[sh].sum() / 1e3),
            marginal_welfare_USD_per_kW_yr=float(np.where(r3, A - MC - B * C, 0.0).sum() / 1e3),
            congestion_rent_MUSD=float((mu * q.sum(0))[sh].sum() / 1e6),
        )
        # other access rules under the same capacity
        f = np.where(u.sum(0) > 1e-12, np.minimum(1.0, C / np.maximum(u.sum(0), 1e-12)), 0.0)
        q_pre = nash_box(u * f)  # capacity allotted in advance, pro rata to the bounds
        q_cut = q_own * np.where(QN > C, C / np.maximum(QN, 1e-12), 1.0)  # proportional cut of the unconstrained bids
        for lab, qq in (("prealloc", q_pre), ("cut", q_cut)):
            an = annual(qq, u, C, sh)
            g_ok, _ = is_gne(qq, u, C)
            row.update(
                {
                    f"{lab}_absorbed_GWh": an["absorbed_GWh"],
                    f"{lab}_welfare_MUSD": an["welfare_MUSD"],
                    f"{lab}_PoA_same_limit": an["PoA_same_limit"],
                    f"{lab}_share_VPP2_pct": 100 * an["q_VPP2_GWh"] / an["absorbed_GWh"],
                    f"{lab}_is_GNE_pct_of_binding_hours": 100 * float(g_ok[r3].mean()) if r3.any() else np.nan,
                }
            )
        row["share_VPP2_pct"] = 100 * row["q_VPP2_GWh"] / row["absorbed_GWh"]
        h = pd.DataFrame(dict(hour=hrs))
        for i, n in enumerate(NAMES):
            h[f"u_{n}"] = u[i][hrs]
            h[f"q_{n}"] = q[i][hrs]
            h[f"q_own_{n}"] = q_own[i][hrs]
        h["mu"] = mu[hrs]
        h["regime"] = np.where(r1[hrs], "R1", np.where(r3[hrs], "R3", "R2"))
        h.to_csv(os.path.join(OUT, f"shared_limit_hourly_C{C:g}.csv"), index=False)
        rows.append(row)
        print(
            f"[shared limit] {tag}: C = {C:g} MW; absorbed {row['absorbed_GWh']:.3f} GWh, optimum under the limit {row['SO_same_GWh']:.3f} GWh, "
            f"PoA {row['PoA_same_limit']:.4f} (against the optimum without the limit {row['ratio_to_optimum_without_limit']:.3f}); "
            f"hours in regimes (i)/(ii)/(iii) {row['hours_R1']}/{row['hours_R2']}/{row['hours_R3']}; mean mu {row['mu_mean_binding']:.1f} USD/MWh",
            flush=True,
        )
    summ = pd.DataFrame(rows)
    ref = summ.iloc[0]
    summ["Q_mono_MW"] = Q_MONO
    summ["Q_comp_MW"] = Q_COMP
    summ["absorption_vs_own_bus_pct"] = 100 * (summ.absorbed_GWh / ref.absorbed_GWh - 1)
    summ["welfare_vs_own_bus_pct"] = 100 * (summ.welfare_MUSD / ref.welfare_MUSD - 1)
    summ.to_csv(os.path.join(OUT, "shared_limit_summary.csv"), index=False)

    # ---- sweep of the shared capacity
    sw = []
    for C in [1, 2, 3, 4, 5, 6, 7, 8, round(Q_MONO, 4), 9, 10, 12, 14, 16, 18, 20]:
        q, mu, _ = variational(u, float(C))
        an = annual(q, u, float(C), sh)
        r1 = sh & (C >= QS - 1e-9)
        r3 = sh & (C <= QN + 1e-9) & ~r1
        r2 = sh & ~r1 & ~r3
        sw.append(
            dict(
                C_MW=C,
                absorbed_GWh=an["absorbed_GWh"],
                SO_same_GWh=an["SO_same_GWh"],
                PoA_same_limit=an["PoA_same_limit"],
                ratio_to_optimum_without_limit=an["ratio_to_optimum_without_limit"],
                welfare_MUSD=an["welfare_MUSD"],
                hours_R1=int(r1.sum()),
                hours_R2=int(r2.sum()),
                hours_R3=int(r3.sum()),
                profit_total_MUSD=sum(an[f"profit_{n}_MUSD"] for n in NAMES),
                share_VPP2_pct=100 * an["q_VPP2_GWh"] / an["absorbed_GWh"],
            )
        )
    sw = pd.DataFrame(sw)
    sw.to_csv(os.path.join(OUT, "shared_limit_sweep.csv"), index=False)
    print(sw.round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", nargs="+", choices=["own", "shared"], default=["own", "shared"])
    ap.add_argument("--hours", type=int, default=0, help="part A: first N surplus hours only (test run)")
    ap.add_argument(
        "--rating57", type=float, default=40.0, help="part A: rating of line 5-7 of the IEEE 30-bus network [MVA]"
    )
    ap.add_argument("--selftest", action="store_true", help="part B: solver checks only")
    ap.add_argument("--capacity", type=float, nargs="+", help="part B: shared capacities C [MW] to solve in detail")
    a = ap.parse_args()
    if a.selftest:
        a.part = ["shared"]
    if "own" in a.part:
        own_buses(a)
    if "shared" in a.part:
        shared_limit(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
