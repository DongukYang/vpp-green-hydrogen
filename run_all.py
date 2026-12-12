#!/usr/bin/env python3
"""
run_all.py — run the scripts of the three layers in order
=========================================================
    python run_all.py --quick             smoke test on synthetic inputs with reduced settings (a few minutes);
                                          writes to results/quick/ and reproduces none of the paper's numbers
    python run_all.py                     full run (about 3.5 h on two cores; needs the open data described
                                          in data/README.md), then verify/verify_paper_numbers.py
    python run_all.py --list              show the stages and their commands
    python run_all.py --from 05 --to 06   a range of stages
    python run_all.py --only 03 s3        selected stages

Every stage is an ordinary script call, printed before it runs; a stage can also be run by hand with the
same command. Outputs go to results/ (or to the folder named by the environment variable VPPGH_RESULTS).
No data are distributed with the code: the quick run generates synthetic wind and weather series, and the
IEEE 30-bus network comes with pandapower.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
M, N, P = "market/", "network/", "plant/"
OPF = [N + "07_network_deliverability.py", "ieee30"]

# (id, layer, what it produces, commands of the full run, commands of the quick run)
STAGES = [
    (
        "01",
        "market",
        "hourly profiles, surplus, forecast features (Sec. 2.1; Fig. 3)",
        [[M + "01_prepare_data.py"]],
        [[M + "01_prepare_data.py", "--synthetic"]],
    ),
    (
        "02",
        "market",
        "day-ahead forecast of WF-21 (Sec. 2.2; Fig. 4; Table S2)",
        [[M + "02_forecast.py"]],
        [[M + "02_forecast.py", "--quick"]],
    ),
    (
        "03",
        "market",
        "hourly game, social optimum, batteries, two-stage dispatch (Secs. 2.3, 3.1; Fig. 5; Tables 8, 11(a))",
        [[M + "03_market_game.py"]],
        [[M + "03_market_game.py", "--days", "20"]],
    ),
    (
        "s1",
        "market",
        "commitment quantile of the day-ahead plan (Sec. 3.4 (iii))",
        [[M + "s1_commitment_quantile.py"]],
        None,
    ),
    (
        "s2",
        "market",
        "forecast skill and persistence forecast (Sec. 3.4 (iii))",
        [[M + "s2_forecast_skill.py"]],
        None,
    ),
    (
        "s3",
        "market",
        "market structure: sign of the cost, slope, concentration (Sec. 3.4 (i); Table 11(b)-(c))",
        [[M + "s3_market_structure.py"]],
        None,
    ),
    (
        "s4",
        "market",
        "export limits scaled (Sec. 3.4 (vi); Table S5)",
        [[M + "s4_export_limits.py"]],
        None,
    ),
    (
        "04",
        "network",
        "equilibrium under network limits: own buses, sweep of a shared limit (Secs. 2.3, 3.5; Tables 11(d), S8)",
        [[N + "04_shared_limit_game.py"]],
        [[N + "04_shared_limit_game.py", "--hours", "12", "--capacity", "5", "10"]],
    ),
    (
        "05",
        "network",
        "connection bus of the plant: siting screen (Sec. 2.4; Fig. 6; Table S3)",
        [
            [N + "05_siting.py"],
            [N + "05_siting.py", "--v-floor", "0.88"],
            [N + "05_siting.py", "--v-floor", "0.92"],
        ],
        [[N + "05_siting.py", "--buses", "3", "5", "11", "29"]],
    ),
    (
        "s5",
        "network",
        "weights of the siting index derived from the data (Sec. 2.4)",
        [[N + "s5_siting_weights.py"]],
        None,
    ),
    (
        "06",
        "plant",
        "plant commitment, cost, battery wear, benefit stack, plant rating (Secs. 2.5, 3.2-3.4; Figs. 7-8; Tables 6-9)",
        [[P + "06_plant_scheduling.py"]],
        [[P + "06_plant_scheduling.py", "--days", "10", "--sizes", "10,20"]],
    ),
    (
        "s6",
        "network",
        "loss factors and delivered cost of hydrogen (Sec. 3.3; Eqs. 10, 14)",
        [[N + "s6_loss_factors.py"]],
        None,
    ),
    (
        "07",
        "network",
        "network deliverability by hourly AC optimal power flow (Sec. 3.5; Tables 10, S6)",
        [
            # main case, plant with battery charging, commitment under the delivered surplus
            OPF,
            OPF + ["--plant-max", "30", "--min-surplus", "20"],
            [N + "07_network_deliverability.py", "uc"],
            # Table S6(a)-(c)
            OPF + ["--free-voltage"],
            OPF + ["--load-scale", "0.5"],
            OPF + ["--el-bus", "2"],
            OPF + ["--el-bus", "5"],
            OPF + ["--el-bus", "11"],
            OPF + ["--el-bus", "29"],
            OPF + ["--base", "redispatch"],
            OPF + ["--base", "opf"],
            [N + "07_network_deliverability.py", "line57"],
        ],
        [
            OPF + ["--hours", "12"],
            OPF + ["--plant-max", "30", "--min-surplus", "20", "--hours", "6"],
            [N + "07_network_deliverability.py", "uc", "--days", "10"],
        ],
    ),
]
IDS = [s[0] for s in STAGES]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="smoke test: synthetic inputs, reduced settings")
    ap.add_argument("--list", action="store_true", help="show the stages and exit")
    ap.add_argument("--from", dest="first", choices=IDS, help="first stage to run")
    ap.add_argument("--to", dest="last", choices=IDS, help="last stage to run")
    ap.add_argument("--only", nargs="+", choices=IDS, help="run only these stages")
    ap.add_argument("--no-verify", action="store_true", help="full run: skip verify/verify_paper_numbers.py")
    a = ap.parse_args()

    i0 = IDS.index(a.first) if a.first else 0
    i1 = IDS.index(a.last) if a.last else len(IDS) - 1
    chosen = [s for i, s in enumerate(STAGES) if i0 <= i <= i1 and (not a.only or s[0] in a.only)]
    plan = [
        (sid, layer, what, (quick if quick is not None else full) if a.quick else full)
        for sid, layer, what, full, quick in chosen
    ]

    if a.list:
        for sid, layer, what, cmds in plan:
            print(f"[{sid}] {layer} layer: {what}")
            for c in cmds:
                print("       python " + " ".join(c))
        return 0

    env = dict(os.environ)
    if a.quick and "VPPGH_RESULTS" not in env:
        env["VPPGH_RESULTS"] = str(ROOT / "results" / "quick")
    out = env.get("VPPGH_RESULTS", str(ROOT / "results"))
    print(f"results folder: {out}")
    t_all = time.time()
    for sid, layer, what, cmds in plan:
        print(f"\n===== [{sid}] {what}", flush=True)
        for c in cmds:
            print("+ python " + " ".join(c), flush=True)
            t0 = time.time()
            rc = subprocess.call([sys.executable] + c, cwd=ROOT, env=env)
            if rc != 0:
                print(f"\nstage {sid} failed (exit code {rc}): python {' '.join(c)}")
                return rc
            print(f"  done in {time.time() - t0:.0f} s", flush=True)
    print(f"\nall stages done in {(time.time() - t_all) / 60:.1f} min; outputs in {out}")

    if a.quick:
        print("quick run: synthetic inputs and reduced settings, so the numbers are not those of the paper.")
        return 0
    if a.no_verify or a.first or a.last or a.only:
        return 0
    print("\n===== comparison with the numbers printed in the paper", flush=True)
    return subprocess.call([sys.executable, "verify/verify_paper_numbers.py", "--strict"], cwd=ROOT, env=env)


if __name__ == "__main__":
    sys.exit(main())
