"""
01_prepare_data.py — hourly profiles, surplus and forecasting features (Section 2.1, Fig. 3)
=============================================================================================
Builds the model inputs from the open data of the four wind plants:

  (a) hourly generation [MW] per site, summed over the units of each plant;
  (b) daily weather features of the WF-21 station;
  (c) the day-ahead feature matrix for the forecast of WF-21 (training 2022-2024, test 2025);
  (d) the 2025 profile of each site on the study network and its surplus, Eq. (1):

          S_i(t) = max( W_i(t) - E_i , 0 )

      W_i(t) generation of site i, E_i its firm export limit. The surplus is the energy the DSO would
      otherwise curtail; it is the feedstock of the electrolyzers.

Inputs : data/raw/wind/*.csv, data/raw/weather/*.xls and config/sites.toml (see data/README.md),
         or --synthetic for random series with the same layout (no download needed)
Outputs: wind_mw.csv, weather_daily.csv, feat_train.csv, feat_test.csv, profiles.npz
         (profiles.npz holds W_<site> and S_<site>, 8,760 hourly values each)
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vppgh.case import EXPORT_LIMIT, SITES  # noqa: E402
from vppgh.paths import OUT, RAW, site_config  # noqa: E402

INST = {"WF-21": 40.0, "WF-14a": 15.0, "WF-9": 25.0, "WF-14b": 10.0}  # installed on the study network [MW]
YEAR = "2025"  # evaluation year


def read_csv_any(path):
    for enc in ("utf-8-sig", "cp949"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise SystemExit(f"cannot decode {path}")


def load_open_data():
    """Hourly generation per site [MW], the daily weather of the WF-21 station and the nameplate ratings [MW],
    from the downloaded files and config/sites.toml."""
    plants, nameplate, station = site_config()
    files = sorted((RAW / "wind").glob("*.csv"))
    if not files:
        sys.exit(f"no generation file in {RAW / 'wind'} (see data/README.md), or run with --synthetic")
    gen = pd.concat([read_csv_any(f) for f in files], ignore_index=True)
    gen.columns = [c.replace("\ufeff", "") for c in gen.columns]  # byte-order mark of some downloads
    gen = gen.drop_duplicates(subset=["발전구분", "호기", "일자"])  # plant, unit, date
    hcols = [f"{h}시" for h in range(1, 25)]  # hourly energy [kWh], hours 1..24
    for c in hcols:
        gen[c] = pd.to_numeric(gen[c], errors="coerce")
    gen["일자"] = pd.to_datetime(gen["일자"], errors="coerce")
    series = {}
    for name, site in plants.items():
        p = gen[gen["발전구분"] == name].groupby("일자")[hcols].sum()  # sum over the units of the plant
        if p.empty:
            sys.exit(f'plant "{name}" (config/sites.toml) not found in the generation files')
        m = p.reset_index().melt(id_vars="일자", value_vars=hcols, var_name="h", value_name="kwh")
        m["hour"] = m["h"].str.replace("시", "").astype(int) - 1
        m["datetime"] = m["일자"] + pd.to_timedelta(m["hour"], unit="h")
        series[site] = m.set_index("datetime")["kwh"].sort_index() / 1000.0
    wind = pd.DataFrame(series)[list(SITES)]

    files = sorted(list((RAW / "weather").glob("*.xls")) + list((RAW / "weather").glob("*.xlsx")))
    if not files:
        sys.exit(f"no weather file in {RAW / 'weather'} (see data/README.md), or run with --synthetic")
    w = pd.concat([pd.read_excel(f) for f in files], ignore_index=True)
    w["일자"] = pd.to_datetime(w["일자"], format="%Y%m%d", errors="coerce")
    wy = w[w["사업소"] == station].copy()  # records of the station's sensors
    if wy.empty:
        sys.exit(f'station "{station}" (config/sites.toml) not found in the weather files')
    wy["wd_sin"] = np.sin(np.radians(pd.to_numeric(wy["풍향"], errors="coerce")))
    wy["wd_cos"] = np.cos(np.radians(pd.to_numeric(wy["풍향"], errors="coerce")))
    for c in ["온도", "습도", "풍속", "강수량"]:  # temperature, humidity, wind speed, precipitation
        wy[c] = pd.to_numeric(wy[c], errors="coerce")
    daily = wy.groupby("일자").agg(
        temp=("온도", "mean"),
        hum=("습도", "mean"),
        ws=("풍속", "mean"),
        ws_max=("풍속", "max"),
        wd_sin=("wd_sin", "mean"),
        wd_cos=("wd_cos", "mean"),
        precip=("강수량", "mean"),
    )
    daily["precip"] = daily["precip"].fillna(0)
    return wind, daily, nameplate


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true", help="random series instead of the open data (quick run)")
    a = ap.parse_args()
    np.random.seed(42)

    # (a), (b) hourly generation and daily weather -------------------------------
    if a.synthetic:
        from vppgh import synthetic

        wind, daily = synthetic.make()
        nameplate = synthetic.NAMEPLATE
        print("SYNTHETIC inputs: the results of this run are not those of the paper")
    else:
        wind, daily, nameplate = load_open_data()
    wind.to_csv(f"{OUT}/wind_mw.csv")
    daily.to_csv(f"{OUT}/weather_daily.csv")
    print("wind_mw.csv:", wind.shape, wind.index.min(), "->", wind.index.max())
    print("weather_daily.csv:", daily.shape)

    # (c) feature matrix: target = WF-21; train 2022-2024, test 2025 ---------------
    df = wind[["WF-21"]].rename(columns={"WF-21": "y"}).copy()
    df["date"] = df.index.normalize()
    wx = daily.reindex(pd.to_datetime(df["date"].unique())).interpolate(limit=5).ffill().bfill()
    df = df.join(wx, on="date")
    df["hod_sin"] = np.sin(2 * np.pi * df.index.hour / 24)
    df["hod_cos"] = np.cos(2 * np.pi * df.index.hour / 24)
    df["doy_sin"] = np.sin(2 * np.pi * df.index.dayofyear / 365)
    df["doy_cos"] = np.cos(2 * np.pi * df.index.dayofyear / 365)
    for lag in [24, 48, 168]:  # only lags available at the day-ahead gate
        df[f"lag{lag}"] = df["y"].shift(lag)
    df["roll168_mean"] = df["y"].shift(24).rolling(168).mean()
    df = df.drop(columns=["date"]).dropna()
    df.loc[:"2024-12-31"].to_csv(f"{OUT}/feat_train.csv")
    df.loc[f"{YEAR}-01-01":f"{YEAR}-12-31"].to_csv(f"{OUT}/feat_test.csv")
    print("features:", df.shape, f"| split {YEAR}-01-01 | n_features =", df.shape[1] - 1)

    # (d) profiles on the study network and surplus, evaluation year ----------------
    # Each metered series is normalized by the nameplate rating and scaled to the capacity installed on the
    # study network. WF-14b uses the profile of WF-14a: only a small part of that plant is metered
    # (Section 2.1).
    w25 = wind.loc[f"{YEAR}-01-01":f"{YEAR}-12-31"]
    prof = {
        "WF-14a": np.clip(w25["WF-14a"].values / nameplate["WF-14a"], 0, 1) * INST["WF-14a"],
        "WF-9": np.clip(w25["WF-9"].values / nameplate["WF-9"], 0, 1) * INST["WF-9"],
        "WF-14b": np.clip(w25["WF-14a"].values / nameplate["WF-14a"], 0, 1) * INST["WF-14b"] * 0.9,
        "WF-21": np.clip(w25["WF-21"].values / nameplate["WF-21"], 0, 1) * INST["WF-21"],
    }
    surplus = {k: np.clip(prof[k] - EXPORT_LIMIT[k], 0, None) for k in prof}
    np.savez(f"{OUT}/profiles.npz", **{f"W_{k}": prof[k] for k in prof}, **{f"S_{k}": surplus[k] for k in prof})
    tot = 0
    for k in ["WF-21", "WF-14a", "WF-9", "WF-14b"]:
        s = surplus[k].sum() / 1000
        tot += s
        print(
            f"{k:7s}: capacity factor {prof[k].mean()/INST[k]*100:5.1f} %  surplus {s:6.2f} GWh/yr"
            f"  share of generation above the limit {surplus[k].sum()/max(prof[k].sum(),1e-9)*100:5.1f} %"
        )
    print(f"total surplus = {tot:.2f} GWh/yr")
    print("profiles.npz written.")


if __name__ == "__main__":
    main()
