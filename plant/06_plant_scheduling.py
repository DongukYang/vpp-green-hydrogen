"""
06_plant_scheduling.py — degradation-aware commitment of the pooled plant (Sections 2.5, 3.2-3.4; Figs. 7-8; Tables 6-9, S4, S7)
==================================================================================================================================
The pooled 20 MW alkaline electrolyzer at the selected bus is fed by the surplus of all sites. Its daily
unit commitment (vppgh/plant.py, Eqs. 11-12) charges every start with a penalty C_su and every MWh
discharged from the plant battery with a cycling cost c_bat.

Parts (--part, default: all four, in this order):
  sweep    start-up penalty C_su = 0 ... 4,000 USD with and without the 10 MW/20 MWh battery (c_bat = 62.5
           USD/MWh): start-stops against hydrogen output (Figs. 7-8, Table S4(a)); the operating point at
           which the stack wear of Eq. (13) is priced; levelized cost of hydrogen (Table 6).
  battery  battery cycling cost c_bat = 0, 31.25, 62.5, 125 USD/MWh (62.5 = 250 USD/kWh over 4,000 cycles)
           in the batteries of the VPPs (Eqs. 6-8) and in the plant battery (Section 3.4 (vii), Table S4(b));
           the case C_su = 1,000 USD, c_bat = 62.5 USD/MWh is the operating point of the paper (Table 8).
  benefit  benefit stack of the plant under three capacity credits for reinforcement deferral, and of the
           market layer (Section 3.3, Table 7).
  sizing   plant ratings 5-50 MW with the battery kept at 10 MW/20 MWh (fixed), scaled with the rating
           (P/2 MW, P MWh) or absent; start penalty at the wear of Eq. (13) for each rating
           (Sections 2.5 and 3.4 (viii), Tables 9 and S7).

Inputs : game_hourly.npz, game_results.csv (03_market_game.py)
Outputs: shutdown_sweep.csv, uc_sample_week.npz, econ_summary.csv                       (sweep)
         battery_degradation_market.csv, battery_degradation_plant.csv                  (battery)
         benefit_stack.csv, plant_hourly_main.csv, startup_cost_sensitivity.csv         (benefit)
         plant_sizing_{fixed,scaled,none}.csv and ..._paper.csv                         (sizing)
Run time: about 12 min in total (one year of daily mixed-integer programs takes about 15 s; about 45 of them).
          --days N restricts every part to the first N days (test run).
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pulp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vppgh import plant  # noqa: E402
from vppgh.case import P_H2, SEC, V_H2, VPPS  # noqa: E402
from vppgh.paths import OUT  # noqa: E402
from vppgh.plant import A_CURT, C_BAT, CRF, DEF_KW_YR, ESS_E, ESS_P, P_MAX  # noqa: E402

C_LOG = 1.5  # compression, storage and transport [USD/kg]
C_BAT_GRID = [0.0, 0.5 * C_BAT, C_BAT, 2 * C_BAT]  # 0, 31.25, 62.5, 125 USD per MWh discharged
C_SU_MAIN = 1000  # start-up penalty of the operating point [USD]
_cache = {}


def run_year(S, c_su, c_bat=C_BAT, p_max=P_MAX, ess_p=ESS_P, ess_e=ESS_E):
    """One year of daily commitments; identical cases are solved once per run of this script."""
    key = (len(S), c_su, c_bat if ess_p > 0 else None, p_max, ess_p, ess_e)
    if key not in _cache:
        _cache[key] = plant.run_year(S, c_su, c_bat, p_max, ess_p, ess_e)
    return _cache[key]


# ------------------------------------------------------------------ (a) start-up penalty
def sweep(S_tot, g):
    T = len(S_tot)
    ndays = T // 24
    rows = []
    sample_traj = {}
    for ess in [False, True]:
        for c_su in [0, 250, 500, 1000, 2000, 4000]:
            P, _, _, n_su = run_year(S_tot, c_su, ess_p=ESS_P if ess else 0.0, ess_e=ESS_E if ess else 0.0)
            e_abs = P.sum()
            rows.append(
                dict(
                    ess=ess,
                    c_su=c_su,
                    absorbed_GWh=e_abs / 1e3,
                    H2_t=e_abs * 1e3 / SEC / 1e3,
                    starts=n_su,
                    starts_per_day=n_su / ndays,
                )
            )
            print(
                f"battery={ess!s:5} C_su={c_su:5d}: absorbed={e_abs/1e3:6.2f} GWh, "
                f"H2={e_abs*1e3/SEC/1e3:6.1f} t, starts={n_su:4d} "
                f"({n_su/ndays:.2f}/day)",
                flush=True,
            )
            if c_su in (0, 1000):
                sample_traj[(ess, c_su)] = P
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/shutdown_sweep.csv", index=False)

    # a winter sample week for Fig. 7 (the last seven days of a shorter test run)
    wk = slice(24 * 30, 24 * 37) if len(S_tot) >= 24 * 37 else slice(max(0, len(S_tot) - 168), len(S_tot))
    np.savez(
        f"{OUT}/uc_sample_week.npz",
        S=S_tot[wk],
        p_no=sample_traj[(False, 0)][wk],
        p_pen=sample_traj[(False, 1000)][wk],
        p_ess=sample_traj[(True, 1000)][wk],
    )

    # operating point at which the stack wear is priced: per start, the stack loses the equivalent of
    # 10 operating hours, Eq. (13)
    C_DEG = plant.degradation_cost()
    print(f"\nwear per start-stop: {C_DEG:.0f} USD")
    best = None
    for _, r in df[df.ess == True].iterrows():  # noqa: E712
        rev = r.absorbed_GWh * 1e3 * V_H2
        cost = r.starts * C_DEG
        net = rev - cost
        if best is None or net > best[0]:
            best = (net, r.c_su, r.starts, r.starts_per_day, r.H2_t, r.absorbed_GWh)
    print(
        f"operating point: C_su={best[1]:.0f} USD, {best[2]:.0f} starts/yr "
        f"({best[3]:.2f}/day), H2={best[4]:.0f} t/yr, net={best[0]/1e6:.2f} MUSD"
    )

    # system economics of the market layer and levelized cost of hydrogen of the plant
    gr = pd.read_csv(f"{OUT}/game_results.csv").iloc[0]
    absorbed = gr["absorbed_NE_ESS_GWh"]  # GWh/yr, equilibrium with the VPP batteries
    curt_value = absorbed * 1e3 * A_CURT  # USD/yr
    peak_red = float(np.percentile(g["Q_ne"], 99.9))  # coincident relief of the equilibrium profile [MW]
    deferral = peak_red * 1e3 * DEF_KW_YR
    H2_t = best[4]
    lcoh = plant.lcoh(H2_t * SEC)  # H2_t x SEC = absorbed MWh
    econ = dict(
        absorbed_GWh=absorbed,
        curtailment_value_MUSD=curt_value / 1e6,
        peak_relief_MW=peak_red,
        deferral_MUSD=deferral / 1e6,
        H2_t=H2_t,
        LCOH_USD_kg=lcoh,
        optimal_starts_per_year=best[2],
        optimal_starts_per_day=best[3],
        deg_cost_per_start_USD=C_DEG,
    )
    pd.DataFrame([econ]).to_csv(f"{OUT}/econ_summary.csv", index=False)
    print("economics:", {k: round(v, 2) for k, v in econ.items()})


# ------------------------------------------------------------------ (b) battery cycling cost
def vpp_battery_day(spill, head, cfg, c_bat):
    """Battery of one VPP, one day, with the throughput cost c_bat (Eqs. 6-8): energy discharged [MWh]."""
    n = 24
    m = pulp.LpProblem("e", pulp.LpMaximize)
    ch = [pulp.LpVariable(f"c{t}", 0, cfg["ess_p"]) for t in range(n)]
    ds = [pulp.LpVariable(f"d{t}", 0, cfg["ess_p"]) for t in range(n)]
    soc = [pulp.LpVariable(f"e{t}", 0, cfg["ess_e"]) for t in range(n)]
    u = [pulp.LpVariable(f"m{t}", cat="Binary") for t in range(n)]
    m += pulp.lpSum((V_H2 - c_bat) * ds[t] for t in range(n))
    for t in range(n):
        m += ch[t] <= spill[t]
        m += ds[t] <= head[t]
        m += ch[t] <= cfg["ess_p"] * u[t]
        m += ds[t] <= cfg["ess_p"] * (1 - u[t])
        prev = soc[t - 1] if t else cfg["ess_e"] / 2
        m += soc[t] == prev + plant.ETA * ch[t] - ds[t] / plant.ETA
    m += soc[n - 1] >= cfg["ess_e"] / 2
    m.solve(plant.SOLVER)
    return sum(v.value() or 0 for v in ds)


def battery(S_tot, g):
    ndays = len(S_tot) // 24
    # market layer: batteries of the VPPs
    rows = []
    t0 = time.time()
    for c_bat in C_BAT_GRID:
        for k, cfg in VPPS.items():
            S, q = g["S_" + k][: len(S_tot)], g["q_" + k][: len(S_tot)]
            spill = np.clip(S - q, 0, None)
            head = np.clip(cfg["el_mw"] - q, 0, None)
            tot = 0.0
            for d in range(ndays):
                sl = slice(24 * d, 24 * d + 24)
                if spill[sl].max() < 1e-9 or head[sl].max() < 1e-9:
                    continue
                tot += vpp_battery_day(spill[sl], head[sl], cfg, c_bat)
            rows.append(
                dict(
                    c_bat=c_bat,
                    vpp=k,
                    extra_absorbed_GWh=tot / 1e3,
                    discharge_GWh=tot / 1e3,
                    cycling_cost_MUSD=tot * c_bat / 1e6,
                    equiv_cycles_per_day=tot / cfg["ess_e"] / ndays,
                )
            )
            print(
                f"[market] c_bat={c_bat:6.2f} {k}: extra {tot/1e3:.3f} GWh, cost {tot*c_bat/1e6:.3f} MUSD", flush=True
            )
    pd.DataFrame(rows).to_csv(f"{OUT}/battery_degradation_market.csv", index=False)
    print(f"[market] done in {time.time()-t0:.0f} s\n")

    # plant layer: (C_su, c_bat) cases. (1250, .) is the wear of Eq. (13) exactly; (0, 0) is free cycling
    # without a start penalty.
    cases = (
        [(c_su, C_BAT) for c_su in (0, 250, 500, 1000, 2000, 4000)]
        + [(1000, c) for c in C_BAT_GRID if c != C_BAT]
        + [(1250, 0.0), (1250, C_BAT), (0, 0.0)]
    )
    rows = []
    for c_su, c_bat in cases:
        t0 = time.time()
        P, _, D, SU = run_year(S_tot, c_su, c_bat)
        P, D = P.sum(), D.sum()
        rows.append(
            dict(
                c_su=c_su,
                c_bat=c_bat,
                absorbed_GWh=P / 1e3,
                H2_t=P * 1e3 / SEC / 1e3,
                starts=int(SU),
                discharge_GWh=D / 1e3,
                cycling_cost_MUSD=D * c_bat / 1e6,
                equiv_cycles_per_day=D / ESS_E / ndays,
            )
        )
        print(
            f"[plant] C_su={c_su:5d} c_bat={c_bat:6.2f}: absorbed {P/1e3:.2f} GWh, H2 {P*1e3/SEC/1e3:.1f} t, "
            f"starts {int(SU)}, discharge {D/1e3:.2f} GWh, cost {D*c_bat/1e6:.3f} MUSD  ({time.time()-t0:.0f} s)",
            flush=True,
        )
        pd.DataFrame(rows).to_csv(f"{OUT}/battery_degradation_plant.csv", index=False)


# ------------------------------------------------------------------ (c) benefit stack
def benefit(S, g):
    """curtailment avoided    = absorbed energy x 95 USD/MWh
    reinforcement deferred = coincident peak relief (99.9th percentile of the hourly electrolyzer load) x 120 USD/kW-yr
                             x capacity credit (100 %, 50 %, and the share implied by the mean load)
    hydrogen shortfall     = (6 USD/kg - LCOH) x hydrogen output
    battery cycling        = discharged energy x 62.5 USD/MWh
    net position           = combined benefit + shortfall - cycling;  20-year present value = combined benefit / CRF"""
    Q_ne = g["Q_ne"]
    gr = pd.read_csv(f"{OUT}/game_results.csv").iloc[0]
    bp = pd.read_csv(f"{OUT}/battery_degradation_plant.csv")
    main_row = bp[(bp.c_su == C_SU_MAIN) & np.isclose(bp.c_bat, C_BAT)].iloc[0]
    lcoh = float(pd.read_csv(f"{OUT}/econ_summary.csv").iloc[0]["LCOH_USD_kg"])

    P, C, D, n_su = run_year(S, C_SU_MAIN)
    draw = P + C - D
    pd.DataFrame(dict(hour=np.arange(len(S)), surplus=S, electrolyzer=P, charge=C, discharge=D, draw=draw)).to_csv(
        f"{OUT}/plant_hourly_main.csv", index=False
    )
    absorbed = P.sum() / 1e3
    h2 = absorbed * 1e6 / SEC / 1e3
    starts = n_su
    print(f"[benefit] operating point: {absorbed:.2f} GWh, {h2:.1f} t, {starts} starts")
    peak = float(np.percentile(P, 99.9))
    mean_draw = float(P.mean())
    cycling = float(main_row.cycling_cost_MUSD)
    rows = []
    for credit_name, credit in [("100%", 1.0), ("50%", 0.5), ("mean draw", round(mean_draw / P_MAX, 2))]:
        curt = absorbed * 1e3 * A_CURT / 1e6
        defer = peak * 1e3 * DEF_KW_YR * credit / 1e6
        short = (P_H2 - lcoh) * h2 * 1e3 / 1e6
        rows.append(
            dict(
                layer="plant",
                capacity_credit=credit_name,
                credit_share=credit,
                absorbed_GWh=absorbed,
                H2_t=h2,
                starts=starts,
                LCOH_USD_kg=lcoh,
                peak_relief_MW=peak,
                mean_draw_MW=mean_draw,
                curtailment_avoided_MUSD=curt,
                reinforcement_deferred_MUSD=defer,
                combined_benefit_MUSD=curt + defer,
                hydrogen_shortfall_MUSD=short,
                battery_cycling_MUSD=-cycling,
                net_position_MUSD=curt + defer + short - cycling,
                PV20_benefit_MUSD=(curt + defer) / CRF,
            )
        )
    # market layer: equilibrium with the VPP batteries, relief at the 99.9th percentile of the equilibrium profile
    bm = pd.read_csv(f"{OUT}/battery_degradation_market.csv")
    cyc_m = float(bm[np.isclose(bm.c_bat, C_BAT)].cycling_cost_MUSD.sum())
    abs_m = float(gr["absorbed_NE_ESS_GWh"])
    peak_m = float(np.percentile(Q_ne, 99.9))
    curt = abs_m * 1e3 * A_CURT / 1e6
    defer = peak_m * 1e3 * DEF_KW_YR / 1e6
    rows.append(
        dict(
            layer="market",
            capacity_credit="100%",
            credit_share=1.0,
            absorbed_GWh=abs_m,
            H2_t=float(gr["H2_NE_ESS_t"]),
            starts=np.nan,
            LCOH_USD_kg=np.nan,
            peak_relief_MW=peak_m,
            mean_draw_MW=float(Q_ne.mean()),
            curtailment_avoided_MUSD=curt,
            reinforcement_deferred_MUSD=defer,
            combined_benefit_MUSD=curt + defer,
            hydrogen_shortfall_MUSD=np.nan,
            battery_cycling_MUSD=-cyc_m,
            net_position_MUSD=curt + defer - cyc_m,
            PV20_benefit_MUSD=(curt + defer) / CRF,
        )
    )
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/benefit_stack.csv", index=False)
    print(df.round(3).to_string(index=False))

    # start-up cost (Section 3.4 (v)): levelized cost and net position at each penalty of the sweep, with the
    # start-stop wear of that point charged, under the three capacity credits on the 20 MW peak relief
    rows = []
    for _, r in bp[np.isclose(bp.c_bat, C_BAT) & (bp.c_su > 0)].sort_values("c_su").iterrows():
        mwh = r.absorbed_GWh * 1e3
        lc = plant.lcoh(mwh)
        base = mwh * A_CURT / 1e6 + (P_H2 - lc) * r.H2_t * 1e3 / 1e6 - r.cycling_cost_MUSD - r.starts * r.c_su / 1e6
        rows.append(
            dict(
                c_su=r.c_su,
                equivalent_hours=r.c_su / (plant.degradation_cost() / plant.H_EQ),
                starts=int(r.starts),
                LCOH_USD_kg=lc,
                **{
                    f"net_position_credit_{name}_MUSD": base + peak * 1e3 * DEF_KW_YR * credit / 1e6
                    for name, credit in [("100", 1.0), ("50", 0.5), ("mean_draw", round(mean_draw / P_MAX, 2))]
                },
            )
        )
    pd.DataFrame(rows).to_csv(f"{OUT}/startup_cost_sensitivity.csv", index=False)


# ------------------------------------------------------------------ (d) plant rating
def sizing(S_tot, batt, sizes):
    T = len(S_tot)
    rows = []
    for Pmax in sizes:
        Pb, Eb = {"fixed": (10.0, 20.0), "scaled": (Pmax / 2, Pmax), "none": (0.0, 0.0)}[batt]
        c_su = plant.degradation_cost(Pmax)
        t0 = time.time()
        traj, _, D, SU = run_year(S_tot, c_su, C_BAT, Pmax, Pb, Eb)
        D = D.sum()
        absd = traj.sum()
        kg = absd * 1e3 / SEC
        capex = plant.CAPEX_EL_KW * 1e3 * Pmax + (plant.CAPEX_E_USD_KWH * Eb + plant.CAPEX_P_KW * Pb) * 1e3
        ann_cost = (
            CRF * capex + plant.OM_FIX * plant.CAPEX_EL_KW * 1e3 * Pmax + plant.C_VAR * absd + c_su * SU + C_BAT * D
        )
        lcoh_paper = (
            (CRF * capex + plant.OM_FIX * plant.CAPEX_EL_KW * 1e3 * Pmax + plant.C_VAR * absd) / kg
            if kg > 0
            else np.nan
        )  # definition of Table 6
        lcoh = ann_cost / kg if kg > 0 else np.nan  # with start wear and cycling
        rev = (P_H2 - C_LOG) * kg
        curt = A_CURT * absd
        peak_relief = float(np.percentile(traj, 99.9))
        rows.append(
            dict(
                P_MW=Pmax,
                Pb_MW=Pb,
                Eb_MWh=Eb,
                absorbed_GWh=absd / 1e3,
                share_pct=100 * absd / S_tot.sum(),
                H2_t=kg / 1e3,
                starts=int(SU),
                cf_pct=100 * absd / (Pmax * T),
                C_su_USD=c_su,
                capex_MUSD=capex / 1e6,
                annual_cost_MUSD=ann_cost / 1e6,
                LCOH_USD_kg=lcoh_paper,
                LCOH_full_USD_kg=lcoh,
                H2_revenue_MUSD=rev / 1e6,
                curtailment_benefit_MUSD=curt / 1e6,
                peak_relief_MW=peak_relief,
                deferral_MUSD=DEF_KW_YR * peak_relief * 1e3 / 1e6,
                net_producer_MUSD=(rev - ann_cost) / 1e6,
                net_system_MUSD=(rev + curt + DEF_KW_YR * peak_relief * 1e3 - ann_cost) / 1e6,
                marginal_H2_t_per_MW=np.nan,
                discharge_GWh=D / 1e3,
            )
        )
        r = rows[-1]
        print(
            f"[{batt}] P={Pmax:4.0f} MW  absorbed {r['absorbed_GWh']:6.2f} GWh ({r['share_pct']:4.1f} %)  H2 {r['H2_t']:6.1f} t  starts {r['starts']:4d}  "
            f"CF {r['cf_pct']:4.1f} %  LCOH {lcoh_paper:5.2f} ({lcoh:5.2f} with wear)  ({time.time()-t0:.0f} s)",
            flush=True,
        )
    df = pd.DataFrame(rows).sort_values("P_MW")
    df["marginal_H2_t_per_MW"] = df.H2_t.diff() / df.P_MW.diff()
    df.to_csv(f"{OUT}/plant_sizing_{batt}.csv", index=False)

    # columns printed in Table 9 and Table S7
    #   short  = (6 USD/kg - LCOH) x hydrogen           hydrogen-sales shortfall [MUSD/yr]
    #   curt   = 95 USD/MWh x absorbed energy           curtailment avoided
    #   def100 = 120 USD/kW-yr x min(rating, 99.9th percentile of the hourly load)   deferral at full capacity credit
    #   defk   = 120 USD/kW-yr x mean load              deferral at the credit implied by the mean load
    #   wear   = start-stops x C_su ;  cyc = 62.5 USD/MWh x battery discharge
    #   net100 = curt + def100 + short - wear - cyc ;  netk = curt + defk + short - wear - cyc
    P = df.P_MW
    absd = df.absorbed_GWh
    h2 = df.H2_t
    short = (P_H2 - df.LCOH_USD_kg) * h2 * 1e3 / 1e6
    curt = A_CURT * absd * 1e3 / 1e6
    relief = np.minimum(P, df.peak_relief_MW)
    def100 = DEF_KW_YR * relief * 1e3 / 1e6
    defk = DEF_KW_YR * (absd * 1e3 / T) * 1e3 / 1e6
    wear = df.starts * df.C_su_USD / 1e6
    cyc = C_BAT * df.discharge_GWh * 1e3 / 1e6
    out = pd.DataFrame(
        dict(
            P=P,
            abs_GWh=absd.round(2),
            share=df.share_pct.round(1),
            H2_t=h2.round(0),
            starts=df.starts,
            CF=df.cf_pct.round(1),
            LCOH=df.LCOH_USD_kg.round(2),
            short=short.round(2),
            curt=curt.round(2),
            relief_MW=relief.round(2),
            def100=def100.round(2),
            defk=defk.round(2),
            wear=wear.round(2),
            cyc=cyc.round(2),
            net100=(curt + def100 + short - wear - cyc).round(2),
            netk=(curt + defk + short - wear - cyc).round(2),
        )
    )
    out.to_csv(f"{OUT}/plant_sizing_{batt}_paper.csv", index=False)
    print(out.to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--part",
        nargs="+",
        choices=["sweep", "battery", "benefit", "sizing"],
        default=["sweep", "battery", "benefit", "sizing"],
    )
    ap.add_argument(
        "--battery",
        nargs="+",
        choices=["fixed", "scaled", "none"],
        default=["fixed", "scaled", "none"],
        help="sizing: battery options",
    )
    ap.add_argument("--sizes", default="5,10,15,20,25,30,35,40,50", help="sizing: plant ratings [MW]")
    ap.add_argument("--days", type=int, default=0, help="first N days only (test run)")
    a = ap.parse_args()
    g = np.load(f"{OUT}/game_hourly.npz")
    S_tot = g["S_tot"]  # surplus of all sites [MW], evaluation year
    if a.days:
        S_tot = S_tot[: 24 * a.days]
    if "sweep" in a.part:
        sweep(S_tot, g)
    if "battery" in a.part:
        battery(S_tot, g)
    if "benefit" in a.part:
        benefit(S_tot, g)
    if "sizing" in a.part:
        for batt in a.battery:
            sizing(S_tot, batt, [float(x) for x in a.sizes.split(",")])


if __name__ == "__main__":
    main()
