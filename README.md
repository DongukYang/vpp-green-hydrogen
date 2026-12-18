# vpp-green-hydrogen

Code for the paper

> D. Yang, W.-H. Park, "Distribution System Operator Dispatch of Competing Virtual Power Plants for Green Hydrogen
> from Surplus Wind Power", *Applied Energy* (Dec. 2026).

The paper studies how a distribution system operator can turn wind surplus above firm export limits into hydrogen.
Its framework has three coupled layers. In the market layer, three virtual power plants compete for the surplus in
an hourly Cournot game. In the network layer, a pooled 20 MW electrolyzer is sited by a voltage-stability screen and
hourly AC optimal power flows test whether the network can deliver the surplus. In the plant layer, the
electrolyzer is scheduled with a degradation-aware unit commitment.

This repository contains the code of these computations, arranged by the three layers, and a script that compares
the outputs with the numbers printed in the paper. It contains code only, no data.

**Scope.** Included are the market layer, the plant layer and the network layer on the IEEE 30-bus network. Not
included are the computations of the paper on the 148-bus distribution system (Section 2.4.1 and the 148-bus
results of Section 3.5, among them the shared-section columns of Table 11(d) and Supplementary Table S8(c)),
because they need the model of that network, which is not distributed. The market game with a shared limit is
included as a solver: it runs the capacity sweep of Supplementary Table S8(d) and any capacity given on the
command line. The figures of the paper are not drawn; the scripts write the numbers behind Figs. 3–8.

## Contents

```
run_all.py                      runs the scripts of the three layers in order (--quick: smoke test on synthetic inputs)

market/                         MARKET LAYER: surplus, forecast and market game (Sections 2.1-2.3, 3.1)
  01_prepare_data.py              hourly profiles and surplus of the four sites           Sec. 2.1, Fig. 3
  02_forecast.py                  day-ahead forecast of WF-21                             Sec. 2.2, Fig. 4, Table S2
  03_market_game.py               hourly game, social optimum, batteries, two-stage       Secs. 2.3, 3.1, Fig. 5, Tables 8, 11(a)
  s1_commitment_quantile.py       commitment at an upper quantile of the forecast         Sec. 3.4 (iii)
  s2_forecast_skill.py            forecast skill, persistence forecast                    Sec. 3.4 (iii)
  s3_market_structure.py          sign of the cost, price slope, concentration            Sec. 3.4 (i), Table 11(b)-(c)
  s4_export_limits.py             firm export limits scaled                               Sec. 3.4 (vi), Table S5

network/                        NETWORK LAYER: siting screen and hourly network check, IEEE 30-bus (Sections 2.4, 3.5)
  04_shared_limit_game.py         market game under network limits, shared limit          Secs. 2.3, 3.5, Tables 11(d), S8
  05_siting.py                    connection bus of the plant                             Sec. 2.4, Fig. 6, Table S3
  07_network_deliverability.py    hourly AC optimal power flow                            Sec. 3.5, Tables 10, S6
  s5_siting_weights.py            weights of the siting index derived from the data       Secs. 2.4, 3.4 (iv)
  s6_loss_factors.py              loss factors, delivered cost of hydrogen                Sec. 3.3, Eqs. (10), (14)

plant/                          PLANT LAYER: degradation-aware unit commitment (Sections 2.5, 3.2-3.4)
  06_plant_scheduling.py          commitment, cost, benefit stack, plant rating           Figs. 7-8, Tables 6, 7, 9, S4, S7

vppgh/                          shared code: case data (Tables 3-4), IEEE 30-bus model, plant model, paths, synthetic inputs
verify/verify_paper_numbers.py  compares the outputs with the numbers printed in the paper
data/README.md                  sources of the inputs and where to put them
config/sites.example.toml       site settings of the open-data files (template)
tests/                          checks that run without any data
```

The two-digit numbers give the order in which the scripts run; `s1` to `s6` are the sensitivity analyses of
Section 3.4. `04_shared_limit_game.py` couples the market and network layers: it clears the market game under the
limits of the network. Every script states at its top what it computes, which equations, figures and tables of the
paper it belongs to, its inputs and outputs, and its run time. `python run_all.py --list` prints all commands.

## Quick start

```bash
pip install -r requirements.txt          # Python 3.11 or newer
python run_all.py --quick                # the three layers on synthetic inputs, a few minutes
pytest -q                                # solver and model checks, a few seconds
```

The quick run needs no data. It generates random wind and weather series (`vppgh/synthetic.py`), takes the IEEE
30-bus network from pandapower and uses reduced settings. It shows that the installation works and what each
script writes (to `results/quick/`); its numbers are not those of the paper.

## Inputs

No data are distributed with the code.

| Input | Layer | Source |
|---|---|---|
| Hourly generation of four wind plants, daily weather | market | open data of Korea South-East Power Co. |
| IEEE 30-bus network | network | `pandapower.networks.case30`, part of pandapower |

[`data/README.md`](data/README.md) names the datasets and gives the file formats and folders. The plant layer
needs no input of its own; it works on the outputs of the market layer. Downloaded files, settings and results
stay on your machine: `data/`, `config/sites.toml` and `results/` are ignored by git. The paper labels its four
wind plants WF-21, WF-9, WF-14a and WF-14b after their connection buses on the IEEE 30-bus network and does not
name them; this repository uses the same labels.

## Running on the open data

1. Download the records and fill in the settings as described in [`data/README.md`](data/README.md).
2. `python run_all.py` runs all stages and then the comparison with the paper. It takes about 3.5 h on a two-core
   machine when the stages run one after the other; most of it is the hourly optimal power flows of stage 07,
   whose runs do not depend on each other and can be started in parallel (`python run_all.py --list` prints the
   commands). Stages can also be run separately, e.g. `python run_all.py --only 03 s3` or
   `python run_all.py --from 05 --to 06`; they exchange results only through the files in `results/`.
3. `python verify/verify_paper_numbers.py` lists every checked number (309 in all) with its place in the paper,
   the printed value, the value found and the tolerance.

| Stage | 01–03, s1–s6 | 04 | 05 | 06 | 07 (12 runs) |
|---|---|---|---|---|---|
| Run time | 3 min | 18 min | 14 min | 12 min | 2.5 h |

## Where each result comes from

| Paper | Layer | Script | Output in `results/` |
|---|---|---|---|
| Sec. 2.1; Fig. 3 | market | `01_prepare_data.py` | `profiles.npz` |
| Sec. 2.2; Fig. 4; Table S2 | market | `02_forecast.py` | `forecast_results.csv`, `pred_series.csv` |
| Secs. 2.3, 3.1; Fig. 5; Tables 4, 8, 11(a) | market | `03_market_game.py` | `game_results.csv`, `shapley.csv`, `ess_value.csv`, `twostage.csv` |
| Sec. 3.4 (i); Table 11(b)–(c) | market | `s3_market_structure.py` | `market_{cost,slope,share}_sweep.csv` |
| Sec. 3.4 (iii) | market | `s1_commitment_quantile.py`, `s2_forecast_skill.py` | `quantile_sensitivity.csv`, `skill_sensitivity.csv`, `persistence_shares.csv` |
| Sec. 3.4 (vi); Table S5 | market | `s4_export_limits.py` | `export_sweep.csv` |
| Sec. 2.4; Fig. 6; Table S3 | network | `05_siting.py` | `siting_results.csv`, `siting_best_bus.csv`, `siting_snapshots.csv` |
| Sec. 3.4 (iv); Sec. 2.4 | network | `05_siting.py --v-floor`, `s5_siting_weights.py` | `siting_results_vfloor*.csv`, `objective_weights.csv` |
| Sec. 3.3; Eqs. (10), (14) | network | `s6_loss_factors.py` | `loss_factors.csv` |
| Sec. 3.5; Table 10 and S6, IEEE 30-bus | network | `07_network_deliverability.py` | `ieee30_opf_summary_*.csv`, `network_uc_bus3.csv` |
| Sec. 3.5; Table S8(a)–(b) | market and network | `04_shared_limit_game.py --part own` | `ne_deliverability_summary.csv`, `ne_capscale.csv` |
| Secs. 2.3, 3.5; Table 11(d), own buses; Table S8(d) | market and network | `04_shared_limit_game.py --part shared` | `shared_limit_{summary,sweep}.csv` |
| Secs. 2.5, 3.2; Figs. 7–8; Tables 6, S4 | plant | `06_plant_scheduling.py --part sweep battery` | `shutdown_sweep.csv`, `econ_summary.csv`, `battery_degradation_{market,plant}.csv` |
| Sec. 3.3; Table 7 | plant | `06_plant_scheduling.py --part benefit` | `benefit_stack.csv`, `startup_cost_sensitivity.csv` |
| Secs. 2.5, 3.4 (viii); Tables 9, S7 | plant | `06_plant_scheduling.py --part sizing` | `plant_sizing_{fixed,scaled,none}_paper.csv` |

A row that names a figure gives the script whose outputs hold the data of that figure. The assumptions of Table 3
and the portfolios of Table 4 are the constants of `vppgh/case.py` and `vppgh/plant.py`.

## Notes on the numbers

* **Deterministic results.** Game, siting, power-flow and commitment results reproduce to the printed precision.
  Counts of hours in which a line is within 0.1 % of its rating can move by an hour or two with the tolerance of
  the interior-point solver. A mixed-integer program with several optimal schedules can return another one on a
  different build of the CBC solver; the printed values were not affected in our runs.
* **Forecast-dependent results.** Table S2, the day-ahead volumes of the two-stage comparison and the commitment
  and skill sensitivities depend on the XGBoost build and platform. The paper prints the values of a run under
  Python 3.11 on Windows (nMAE of the ensemble 7.83 %, 1.27 GWh executed day-ahead, real-time share 75.2 %); a run
  under Python 3.13 on Linux gives 7.87 %, 1.24 GWh and 75.8 %. These values are checked with a 5 % tolerance.
  Nothing else in the paper depends on the forecast.
* **Shared limit.** `04_shared_limit_game.py` reproduces the column "Own buses" of Table 11(d) and the capacity
  sweep of Table S8(d). The other columns of Table 11(d) and Table S8(c) belong to the 148-bus system and are not
  computed; `--capacity` clears the game at any shared capacity.
* **Concentration sweep of Table 11(c).** `s3_market_structure.py` reconstructs this row; its values agree with the
  printed ones to within 0.01.

## Citation

If you use this code, please cite the paper. Volume, article number and DOI will be added here and in
[`CITATION.cff`](CITATION.cff) on publication.

```bibtex
@article{yang2027dso,
  author  = {Yang, Donguk and Park, Woan-Ho},
  title   = {Distribution System Operator Dispatch of Competing Virtual Power Plants for Green Hydrogen
             from Surplus Wind Power},
  journal = {Applied Energy},
  volume  = {431},
  pages   = {129597},
  year    = {2027},
  doi     = {10.1016/j.apenergy.2026.129597}
}
```

## Licence

MIT ([`LICENSE`](LICENSE)). The licence covers the code of this repository. The repository contains no data and no
figures or text of the paper.

## Contact

Questions about the code: please open an issue in this repository.
