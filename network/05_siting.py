"""
05_siting.py — connection bus of the pooled electrolyzer (Section 2.4; Fig. 6, Table S3)
=========================================================================================
AC power-flow screening of the candidate buses of the IEEE 30-bus network (pandapower case30).
  For each load bus n, with the surplus of the peak-surplus hour injected at the VPP buses and the 20 MW
  plant (Q = 0.10 P) at bus n:
      V_min(n)    lowest bus voltage,
      loss(n)     active losses of lines and transformers,
      lambda(n)   loadability margin: the largest additional load at bus n for which the power flow
                  still converges with every voltage at or above 0.90 pu,
  combined into the siting index of Eq. (9),
      SI(n) = 0.4 V_min^(n) + 0.4 lambda^(n) - 0.2 loss^(n)      (hats: min-max normalization).
  The screen is run in the three steps discussed in Section 2.4, because the width of the search matters:
      step 1   loadability searched in 1 MW steps up to 120 MW: thirteen candidates saturate at the bound,
               the loadability term no longer separates the leading buses, and bus 11 comes first;
      step 2   the saturated buses searched again up to 400 MW by bisection: bus 3 comes first;
      step 3   generator reactive-power limits enforced, all candidates, 400 MW range. Reported in the
               paper (Fig. 6, Table S3).
  Robustness to the snapshot (Section 2.4): the loadability of the five leading buses at the hour closest
  to the median surplus and at the hour whose surplus is most concentrated at the WF-9 bus.
  --v-floor 0.88 (or 0.92) repeats step 3 with another voltage threshold (Section 3.4 (iv)).

Inputs : game_hourly.npz, profiles.npz (01, 03)
Outputs: siting_bound120.csv, siting_bound400.csv, siting_results.csv, siting_best_bus.csv,
         siting_snapshots.csv [, siting_results_vfloor<x>.csv]
Run time: about 8 min (a --v-floor run about 3 min); --buses limits the candidates for a test.
"""

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pandapower as pp
import pandapower.networks as pn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vppgh.case import EXPORT_LIMIT, VPP_BUS, VPPS  # noqa: E402
from vppgh.paths import OUT  # noqa: E402

warnings.filterwarnings("ignore")

P_EL = 20.0  # pooled electrolyzer plant [MW]
Q_RATIO = 0.10  # Q/P of the plant (power factor 0.995 lagging)
WEIGHTS = (0.4, 0.4, 0.2)  # Eq. (9): V_min, lambda, loss (the loss term enters with a negative sign)


def siting_index(df):
    """Min-max normalization over the candidates and the index of Eq. (9)."""
    for c in ("vmin", "lam", "loss"):
        x = df[c]
        df[c + "_n"] = (x - x.min()) / (x.max() - x.min() + 1e-12)
    df["SI"] = WEIGHTS[0] * df["vmin_n"] + WEIGHTS[1] * df["lam_n"] - WEIGHTS[2] * df["loss_n"]
    return df.sort_values("SI", ascending=False)


def step1_bound120(snap, buses=None):
    """First screen: the whole output of the sites (export limit plus surplus) injected, loadability in
    1 MW steps up to 120 MW, no generator reactive limits."""
    export = {v: sum(EXPORT_LIMIT[s] for s in VPPS[v]["sites"]) for v in VPPS}

    def build_net():
        net = pn.case30()
        for v, b in VPP_BUS.items():
            pp.create_sgen(net, bus=b, p_mw=export[v] + snap[v], q_mvar=0.0, name=f"wind_{v}")
        return net

    base = build_net()
    pp.runpp(base, numba=False)
    cand = [b for b in base.bus.index if b not in base.ext_grid.bus.values and b not in base.gen.bus.values]
    if buses:  # test run on a subset of the candidates
        cand = [b for b in cand if b in buses]
    rows = []
    for k in cand:
        net = build_net()
        ld = pp.create_load(net, bus=k, p_mw=P_EL, q_mvar=P_EL * Q_RATIO, name="EL")
        try:
            pp.runpp(net, max_iteration=30, numba=False)
        except Exception:
            rows.append(dict(bus=k, vmin=np.nan, loss=np.nan, lam=0, dvdp=np.nan))
            continue
        vmin = net.res_bus.vm_pu.min()
        loss = net.res_line.pl_mw.sum() + net.res_trafo.pl_mw.sum()
        v0 = net.res_bus.vm_pu.at[k]  # voltage sensitivity at the connection bus
        net.load.at[ld, "p_mw"] = P_EL + 1.0
        pp.runpp(net, numba=False)
        dvdp = (net.res_bus.vm_pu.at[k] - v0) / 1.0 * 1000  # mpu/MW
        lam, P = 0.0, P_EL  # raise the load until V < 0.90 pu or divergence
        while P < 120:
            net.load.at[ld, "p_mw"] = P
            net.load.at[ld, "q_mvar"] = P * Q_RATIO
            try:
                pp.runpp(net, max_iteration=30, numba=False)
            except Exception:
                break
            if net.res_bus.vm_pu.min() < 0.90:
                break
            lam, P = P, P + 1.0
        rows.append(dict(bus=k, vmin=vmin, loss=loss, lam=lam, dvdp=dvdp))
    df = siting_index(pd.DataFrame(rows).dropna().set_index("bus"))
    df.to_csv(f"{OUT}/siting_bound120.csv")
    print(df[["vmin", "loss", "lam", "dvdp", "SI"]].head(8).round(4))
    print(
        f"step 1 (120 MW bound): first-ranked bus {int(df.index[0])}; "
        f"{int((df.lam >= 119).sum())} of {len(cand)} candidates saturate at the bound"
    )
    return int(df.index[0])


def power_flow(inj, k, p, q_lims, v_floor=0.90):
    """case30 with the surplus injections inj {bus: MW} and the plant load p at bus k.
    Returns (feasible, V_min, losses)."""
    net = pn.case30()
    for b, pw in inj.items():
        pp.create_sgen(net, bus=b, p_mw=pw, q_mvar=0.0)
    pp.create_load(net, bus=k, p_mw=p, q_mvar=p * Q_RATIO)
    try:
        if q_lims:
            pp.runpp(net, max_iteration=40, enforce_q_lims=True, numba=False)
        else:
            pp.runpp(net, max_iteration=30, numba=False)
    except Exception:
        return False, None, None
    vm = net.res_bus.vm_pu.min()
    if vm < v_floor:
        return False, vm, None
    return True, vm, net.res_line.pl_mw.sum() + net.res_trafo.pl_mw.sum()


def collapse_point(inj, k, q_lims, v_floor=0.90):
    """Largest plant load at bus k within the voltage threshold: bisection over 20-400 MW (11 halvings)."""
    lo, hi = P_EL, 400.0
    if power_flow(inj, k, hi, q_lims, v_floor)[0]:
        return hi  # feasible even at the upper bound
    for _ in range(11):  # about 0.2 MW resolution
        mid = (lo + hi) / 2
        if power_flow(inj, k, mid, q_lims, v_floor)[0]:
            lo = mid
        else:
            hi = mid
    return lo


def step2_bound400(inj):
    """The buses that saturate in step 1 searched again up to 400 MW; the others keep their step-1 value."""
    prev = pd.read_csv(f"{OUT}/siting_bound120.csv")
    targets = prev[prev["lam"] >= 115]["bus"].astype(int).tolist()
    print(f"step 2: {len(targets)} buses at or near the 120 MW bound searched again: {targets}")
    rows = []
    for k in targets:
        ok0, vmin, loss = power_flow(inj, k, P_EL, q_lims=False)
        if not ok0:
            rows.append(dict(bus=k, vmin=np.nan, loss=np.nan, lam=0))
            continue
        lam = collapse_point(inj, k, q_lims=False)
        rows.append(dict(bus=k, vmin=vmin, loss=loss, lam=round(lam, 1)))
        print(f"  bus {k:2d}: Vmin={vmin:.4f}  loss={loss:.2f} MW  largest load={lam:.1f} MW")
    merged = prev.copy()
    for _, r in pd.DataFrame(rows).iterrows():
        merged.loc[merged["bus"] == r["bus"], "lam"] = r["lam"]
    for c, tgt in [("vmin", "vmin_n"), ("lam", "lam_n")]:
        x = merged[c]
        merged[tgt] = (x - x.min()) / (x.max() - x.min())
    x = merged["loss"]
    merged["loss_n"] = (x - x.min()) / (x.max() - x.min())
    merged["SI"] = 0.4 * merged["vmin_n"] + 0.4 * merged["lam_n"] - 0.2 * merged["loss_n"]
    merged = merged.sort_values("SI", ascending=False)
    merged.to_csv(f"{OUT}/siting_bound400.csv", index=False)
    print(merged[["bus", "vmin", "loss", "lam", "SI"]].head(8).to_string(index=False))
    print(f"step 2 (400 MW bound): first-ranked bus {int(merged.iloc[0]['bus'])}")
    return int(merged.iloc[0]["bus"])


def step3_q_limits(inj, v_floor=0.90):
    """All candidates with generator reactive-power limits enforced; lambda is the margin beyond 20 MW."""
    cand = pd.read_csv(f"{OUT}/siting_bound120.csv")["bus"].astype(int).tolist()
    rows = []
    for k in cand:
        ok0, vmin, loss = power_flow(inj, k, P_EL, q_lims=True, v_floor=v_floor)
        if not ok0:
            rows.append(dict(bus=k, vmin=(vmin if vmin else np.nan), loss=np.nan, lam=0.0))
            print(f"  bus {k:2d}: cannot host the 20 MW plant (Vmin={vmin})")
            continue
        lam = collapse_point(inj, k, q_lims=True, v_floor=v_floor)
        rows.append(dict(bus=k, vmin=vmin, loss=loss, lam=round(lam - P_EL, 1)))
        print(f"  bus {k:2d}: Vmin={vmin:.4f}  loss={loss:.2f}  margin lambda={lam-P_EL:.1f} MW")
    df = pd.DataFrame(rows).dropna()
    for c, tgt in [("vmin", "vmin_n"), ("lam", "lam_n")]:
        x = df[c]
        df[tgt] = (x - x.min()) / (x.max() - x.min() + 1e-12)
    x = df["loss"]
    df["loss_n"] = (x - x.min()) / (x.max() - x.min() + 1e-12)
    df["SI"] = 0.4 * df["vmin_n"] + 0.4 * df["lam_n"] - 0.2 * df["loss_n"]
    df = df.sort_values("SI", ascending=False)
    name = "siting_results.csv" if v_floor == 0.90 else f"siting_results_vfloor{v_floor:g}.csv"
    df.to_csv(f"{OUT}/{name}", index=False)
    print(df[["bus", "vmin", "loss", "lam", "SI"]].head(8).to_string(index=False))
    print(
        f"step 3 (generator reactive limits, threshold {v_floor:g} pu): first-ranked bus {int(df.iloc[0]['bus'])}, "
        f"five leading buses {df.bus.head(5).astype(int).tolist()}"
    )
    return df


def snapshot_robustness(S, top5):
    """Loadability of the five leading buses at two other injection patterns: the surplus hour closest to the
    median of the positive surplus, and the hour above 5 MW whose surplus is most concentrated at the WF-9 bus."""
    tot = S.sum(axis=1)
    pos = np.where(tot > 0)[0]
    hours = {"peak": int(np.argmax(tot)), "median": int(pos[np.argmin(np.abs(tot[pos] - np.percentile(tot[pos], 50)))])}
    ratio = np.divide(S[:, 1], tot, out=np.zeros_like(tot), where=tot > 5)
    hours["WF-9"] = int(np.argmax(ratio * (tot > 5)))
    rows = []
    for name, t in hours.items():
        inj = {b: float(S[t, i]) for i, b in enumerate(VPP_BUS.values())}
        lam = {b: round(collapse_point(inj, b, q_lims=True) - P_EL, 1) for b in top5}
        order = sorted(top5, key=lambda b: -lam[b])
        rows.append(
            dict(
                snapshot=name,
                hour=t,
                surplus_MW=float(tot[t]),
                share_at_bus9_pct=100 * float(S[t, 1] / tot[t]),
                **{f"lambda_bus{b}": lam[b] for b in top5},
                ordering=" ".join(map(str, order)),
                ordering_preserved=order == top5,
            )
        )
        print(
            f"  {name:6s} snapshot (hour {t}, {tot[t]:.1f} MW): lambda "
            + ", ".join(f"bus {b}: {lam[b]:.0f}" for b in top5)
            + f" MW; ordering preserved: {order == top5}"
        )
    pd.DataFrame(rows).to_csv(f"{OUT}/siting_snapshots.csv", index=False)


def run_screen(a):
    g = np.load(f"{OUT}/game_hourly.npz")
    mi = np.load(f"{OUT}/profiles.npz")
    if a.v_floor != 0.90:  # threshold sensitivity: step 3 only
        S = mi["S_WF-21"] + mi["S_WF-14a"] + mi["S_WF-9"] + mi["S_WF-14b"]
        t_pk = int(np.argmax(S))
        inj = {21: mi["S_WF-21"][t_pk], 9: mi["S_WF-9"][t_pk], 14: mi["S_WF-14a"][t_pk] + mi["S_WF-14b"][t_pk]}
        step3_q_limits(inj, a.v_floor)
        return
    # peak-surplus snapshot
    t_peak = int(np.argmax(g["S_tot"]))
    snap = {v: float(g[f"S_{v}"][t_peak]) for v in VPPS}
    print(f"peak-surplus hour t={t_peak}: {snap} (sum {sum(snap.values()):.1f} MW)")
    b1 = step1_bound120(snap, a.buses)
    S = mi["S_WF-21"] + mi["S_WF-14a"] + mi["S_WF-9"] + mi["S_WF-14b"]
    t_pk = int(np.argmax(S))
    inj = {21: mi["S_WF-21"][t_pk], 9: mi["S_WF-9"][t_pk], 14: mi["S_WF-14a"][t_pk] + mi["S_WF-14b"][t_pk]}
    b2 = step2_bound400(inj)
    df = step3_q_limits(inj)
    pd.DataFrame(
        [
            dict(step=1, search_bound_MW=120, generator_q_limits=False, best_bus=b1),
            dict(step=2, search_bound_MW=400, generator_q_limits=False, best_bus=b2),
            dict(step=3, search_bound_MW=400, generator_q_limits=True, best_bus=int(df.iloc[0]["bus"])),
        ]
    ).to_csv(f"{OUT}/siting_best_bus.csv", index=False)
    if a.buses:  # test run on a subset of the candidates
        print("\n--buses given: snapshot robustness skipped")
        return
    print("\nsnapshot robustness of the five leading buses")
    Sk = np.column_stack([g[f"S_{v}"] for v in VPPS])
    snapshot_robustness(Sk, df.bus.head(5).astype(int).tolist())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--v-floor", type=float, default=0.90, help="voltage threshold of the loadability search [pu]")
    ap.add_argument(
        "--buses",
        type=int,
        nargs="+",
        help="screen only these candidate buses (test run; the snapshot robustness is skipped)",
    )
    run_screen(ap.parse_args())


if __name__ == "__main__":
    main()
