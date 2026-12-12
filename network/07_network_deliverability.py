"""
07_network_deliverability.py — can the pooled surplus reach the plant? (Section 3.5; Tables 10 and S6)
======================================================================================================
Hourly AC optimal power flow on the IEEE 30-bus network over the surplus hours of the evaluation year. In
every hour
  - the surplus S_k(t) of each VPP is a curtailable injection, 0 <= g_k <= S_k(t);
  - the plant is a controllable load, 0 <= p <= P_max (20 MW; 30 MW when the battery charges on top of the
    electrolyzer), rewarded 1 per MWh absorbed; a token cost of 0.01 per MWh is put on grid import;
  - the grid may not export and may import no more than in the base case without surplus, so the plant is
    fed only by surplus that the network carries;
  - every line is held to its rating and every bus voltage within +-5 %.
The energy delivered to the plant is compared with the benchmark min{S(t), P_max} without network limits.

Sub-commands:
  ieee30    surplus at the VPP buses 21, 9 and 14, plant at --el-bus (3 = selected). The base case of the
            dataset overloads line 5-7; --base selects one of three feasible base cases (vppgh/ieee30.py):
            'rating' (line re-rated to 40 MVA, main case), 'redispatch', 'opf'.
  line57    is there a dispatch within the generator limits that leaves line 5-7 a margin below its 32 MVA
            rating without another line reaching its rating?
  uc        the plant commitment of 06_plant_scheduling.py solved again with only the surplus that the
            network delivers to the plant bus (needs the two ieee30 runs of the main case).

Inputs : profiles.npz, game_hourly.npz
Outputs: ieee30_opf_hourly_<tag>.csv, ieee30_opf_summary_<tag>.csv, network_uc_bus<b>.csv
Run time: about 15 min per full-year run; --hours N limits a run to the first N surplus hours.
The runs of the paper are listed in run_all.py.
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
from vppgh import ieee30, plant  # noqa: E402
from vppgh.case import SEC, VPP_BUS  # noqa: E402
from vppgh.paths import OUT  # noqa: E402

warnings.filterwarnings("ignore")
P_EL = 20.0


# ================================================================== hourly optimal power flow
def run_ieee30(a):
    m = np.load(os.path.join(OUT, "profiles.npz"))
    S = {"VPP1": m["S_WF-21"], "VPP2": m["S_WF-9"], "VPP3": m["S_WF-14a"] + m["S_WF-14b"]}
    S_pool = S["VPP1"] + S["VPP2"] + S["VPP3"]
    hrs = np.where(S_pool > max(1e-9, a.min_surplus))[0]
    if a.hours:
        hrs = hrs[: a.hours]
    net, sg, el, L0, p_gen, p0 = ieee30.build(a.base, a.rating57, a.el_bus, a.plant_max, a.load_scale, a.free_voltage)
    LINE57 = ieee30.LINE57
    tag = (
        f"bus{a.el_bus}_{a.base}"
        + (f"{a.rating57:g}" if a.base == "rating" else "")
        + ("_freeV" if a.free_voltage else "")
        + (f"_pmax{a.plant_max:g}" if a.plant_max != P_EL else "")
        + (f"_smin{a.min_surplus:g}" if a.min_surplus > 0 else "")
        + (f"_ls{a.load_scale:g}" if a.load_scale != 1.0 else "")
    )
    print(
        f"[ieee30] base={a.base}: dispatch {np.round(p_gen, 2).tolist()} MW, import {p0:.2f} MW, "
        f"base-case max loading {L0.max():.1f} % (line 5-7: {L0[LINE57]:.1f} %), {len(hrs)} surplus hours",
        flush=True,
    )
    part = os.path.join(OUT, f"ieee30_opf_hourly_{tag}.partial.csv")
    rows = pd.read_csv(part).to_dict("records") if os.path.exists(part) else []
    done = {int(r["hour"]) for r in rows}
    t0 = time.time()
    for i, t in enumerate(hrs):
        if int(t) in done:
            continue
        for k in VPP_BUS:
            net.sgen.at[sg[k], "max_p_mw"] = max(float(S[k][t]), 0.0)
        bench = min(float(S_pool[t]), a.plant_max)
        ok = True
        try:
            pp.runopp(net, verbose=False, init="pf", numba=False)
        except Exception:
            try:
                pp.runopp(net, verbose=False, init="flat", numba=False)
            except Exception:
                ok = False
        if not ok:
            rows.append(dict(hour=int(t), ok=0, surplus=float(S_pool[t]), absorbed_bench=bench))
            continue
        L = net.res_line.loading_percent.values
        used = float(net.res_sgen.p_mw.loc[list(sg.values())].sum())
        p = float(net.res_load.p_mw.at[el])
        d = min(p, bench)
        binding = [f"{int(net.line.from_bus[j])}-{int(net.line.to_bus[j])}" for j in np.where(L >= 99.9)[0]]
        rows.append(
            dict(
                hour=int(t),
                ok=1,
                surplus=float(S_pool[t]),
                absorbed_bench=bench,
                absorbed_opf=p,
                delivered=d,
                wind_used=used,
                curtailed=float(S_pool[t]) - used,
                displaced_import=used - d,
                import_=float(net.res_ext_grid.p_mw.iloc[0]),
                vmin=float(net.res_bus.vm_pu.min()),
                vmax=float(net.res_bus.vm_pu.max()),
                load57=float(L[LINE57]),
                binding_lines=";".join(binding),
            )
        )
        if i % 250 == 0:
            print(f"  {i}/{len(hrs)}  {time.time() - t0:.0f}s", flush=True)
            pd.DataFrame(rows).to_csv(part, index=False)
    df = pd.DataFrame(rows).sort_values("hour")
    df.to_csv(os.path.join(OUT, f"ieee30_opf_hourly_{tag}.csv"), index=False)
    if os.path.exists(part):
        os.remove(part)
    ok = df.ok == 1
    at_rating = ok & (df.binding_lines.fillna("").astype(str).str.len() > 0)
    summ = dict(
        network="IEEE 30-bus",
        base=a.base,
        rating57=a.rating57 if a.base == "rating" else 32.0,
        el_bus=a.el_bus,
        dispatch=";".join(f"{x:.2f}" for x in p_gen),
        import_mw=p0,
        base_max_loading=float(L0.max()),
        base_load57=float(L0[LINE57]),
        hours=len(df),
        infeasible=int((~ok).sum()),
        surplus_GWh=df.surplus.sum() / 1e3,
        bench_GWh=df.absorbed_bench.sum() / 1e3,
        delivered_GWh=df.delivered[ok].sum() / 1e3,
        share_of_bench=df.delivered[ok].sum() / df.absorbed_bench.sum(),
        curtailed_GWh=df.curtailed[ok].sum() / 1e3,
        displaced_GWh=df.displaced_import[ok].sum() / 1e3,
        hours_line_binding=int((df.binding_lines[ok].fillna("") != "").sum()),
        binding_top=";".join(
            f"{k}:{v}" for k, v in df.binding_lines[ok].replace("", np.nan).dropna().value_counts().head(3).items()
        ),
        max_load57=float(df.load57[ok].max()),
        vmin=float(df.vmin[ok].min()),
        vmax=float(df.vmax[ok].max()),
        mean_delivered_when_binding_MW=float(df.delivered[at_rating].mean()) if at_rating.any() else np.nan,
    )
    pd.DataFrame([summ]).to_csv(os.path.join(OUT, f"ieee30_opf_summary_{tag}.csv"), index=False)
    for k, v in summ.items():
        print(f"  {k:20s} {v}")


# ================================================================== margin of line 5-7 in the IEEE 30-bus dataset
def run_line57(a):
    """An AC OPF with the loading of line 5-7 capped at (100 - margin) % and every other line at 100 % is solved
    for a set of margins; the feasibility of the OPF does not depend on its objective."""

    def run(cap):
        net = pn.case30()
        net.line["max_loading_percent"] = 100.0
        net.trafo["max_loading_percent"] = 100.0
        net.line.loc[ieee30.LINE57, "max_loading_percent"] = cap
        net.bus["min_vm_pu"] = 0.95
        net.bus["max_vm_pu"] = 1.05
        try:
            pp.runopp(net, verbose=False, numba=False)
        except Exception:
            return "infeasible", None
        l = net.res_line.loading_percent
        return "feasible", sorted(((round(v, 1), int(i)) for i, v in l.items()), reverse=True)[:3]

    net = pn.case30()
    pp.runpp(net, numba=False)
    r = net.res_line.loc[ieee30.LINE57]
    print(
        "base case: line 5-7 loading %.1f %% (current basis), S = %.2f MVA, V = %.3f pu"
        % (
            r.loading_percent,
            (r.p_from_mw**2 + r.q_from_mvar**2) ** 0.5,
            net.res_bus.vm_pu[net.line.from_bus[ieee30.LINE57]],
        )
    )
    for cap in [100, 99.5, 99, 98.5, 98, 97, 95]:
        print("cap on line 5-7 = %5.1f %%:" % cap, *run(cap), "  (three highest loadings [%], line index)")


# ================================================================== commitment under the delivered surplus
def run_uc(a):
    """S_eff(t) = min(S(t), D(t)), D(t) the largest plant draw the network carries in hour t: from the 20 MW run
    where S(t) <= 20 MW, from the 30 MW run (electrolyzer at rating plus battery charging) where S(t) > 20 MW."""
    S = np.load(os.path.join(OUT, "game_hourly.npz"))["S_tot"]
    f20, f30 = (
        f"ieee30_opf_hourly_bus{a.el_bus}_rating40.csv",
        f"ieee30_opf_hourly_bus{a.el_bus}_rating40_pmax30_smin20.csv",
    )
    o20 = pd.read_csv(os.path.join(OUT, f20))
    o30 = pd.read_csv(os.path.join(OUT, f30))
    print(f"[uc] deliverability from {f20} and {f30}")
    cap = S.copy()  # hours without surplus stay at zero
    hi = set(o30.hour.astype(int))
    for r in o20.itertuples():  # S <= 20 MW: 20 MW run
        if int(r.hour) not in hi:
            cap[int(r.hour)] = min(S[int(r.hour)], r.delivered) if r.ok == 1 else 0.0
    for r in o30.itertuples():  # S > 20 MW: 30 MW run
        cap[int(r.hour)] = min(S[int(r.hour)], r.delivered) if r.ok == 1 else min(S[int(r.hour)], plant.P_MAX)
    S_eff = np.minimum(S, cap)
    if a.days:
        S, S_eff = S[: 24 * a.days], S_eff[: 24 * a.days]
    print(
        f"[uc] bus {a.el_bus}: surplus {S.sum()/1e3:.2f} GWh, deliverable {S_eff.sum()/1e3:.2f} GWh, "
        f"hours limited {(S_eff < S - 1e-6).sum()}"
    )
    rows = []
    for c_su in (1000, 1250):
        for case, sur in (("unconstrained", S), ("network-constrained", S_eff)):
            t0 = time.time()
            P, C, D, n = plant.run_year(sur, c_su)
            absorbed = P.sum()  # MWh into the electrolyzer
            rows.append(
                dict(
                    case=case,
                    c_su=c_su,
                    absorbed_GWh=absorbed / 1e3,
                    network_draw_GWh=(P + C - D).sum() / 1e3,
                    H2_t=absorbed * 1e3 / SEC / 1e3,
                    starts=n,
                    discharge_GWh=D.sum() / 1e3,
                    cycling_cost_MUSD=D.sum() * plant.C_BAT / 1e6,
                    LCOH_USD_kg=plant.lcoh(absorbed),
                    hours_draw_above_20MW=int(((P + C - D) > plant.P_MAX + 1e-6).sum()),
                )
            )
            r = rows[-1]
            print(
                f"  C_su={c_su} {case:20s} absorbed {r['absorbed_GWh']:.3f} GWh, H2 {r['H2_t']:.1f} t, "
                f"starts {r['starts']}, LCOH {r['LCOH_USD_kg']:.3f}, draw>20 MW in {r['hours_draw_above_20MW']} h "
                f"({time.time() - t0:.0f} s)",
                flush=True,
            )
    df = pd.DataFrame(rows)
    for c_su in (1000, 1250):
        u = df[(df.c_su == c_su) & (df.case == "unconstrained")].iloc[0]
        n = df[(df.c_su == c_su) & (df.case == "network-constrained")].iloc[0]
        print(
            f"  C_su={c_su}: absorption {n.absorbed_GWh / u.absorbed_GWh:.4f} of unconstrained "
            f"(loss {u.absorbed_GWh - n.absorbed_GWh:.3f} GWh), H2 {n.H2_t / u.H2_t:.4f}, "
            f"LCOH {u.LCOH_USD_kg:.3f} -> {n.LCOH_USD_kg:.3f}"
        )
    df.to_csv(os.path.join(OUT, f"network_uc_bus{a.el_bus}.csv"), index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="network", required=True)

    p = sub.add_parser("ieee30", help="hourly OPF on the IEEE 30-bus network")
    p.add_argument("--base", choices=["rating", "redispatch", "opf"], default="rating")
    p.add_argument("--rating57", type=float, default=40.0, help="rating of line 5-7 [MVA] for --base rating")
    p.add_argument("--el-bus", type=int, default=3)
    p.add_argument("--hours", type=int, default=0, help="first N surplus hours only")
    p.add_argument("--free-voltage", action="store_true", help="generator voltage set-points free within the band")
    p.add_argument(
        "--plant-max",
        type=float,
        default=P_EL,
        help="largest plant draw [MW]; 30 = electrolyzer 20 + battery charging 10",
    )
    p.add_argument("--min-surplus", type=float, default=0.0, help="only hours whose surplus exceeds this [MW]")
    p.add_argument("--load-scale", type=float, default=1.0, help="scale demand and dispatch (0.5 = half the demand)")
    p.set_defaults(func=run_ieee30)

    p = sub.add_parser("line57", help="margin of line 5-7 in the IEEE 30-bus dataset")
    p.set_defaults(func=run_line57)

    p = sub.add_parser("uc", help="plant commitment under the surplus delivered on the IEEE 30-bus network")
    p.add_argument("--el-bus", type=int, default=3)
    p.add_argument("--days", type=int, default=0, help="first N days only (test run)")
    p.set_defaults(func=run_uc)

    a = ap.parse_args()
    a.func(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
