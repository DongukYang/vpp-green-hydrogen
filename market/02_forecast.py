"""
02_forecast.py — day-ahead wind-power forecast of WF-21 (Section 2.2, Fig. 4, Table S2)
=========================================================================================
No feature is newer than t-24 h, so every model can be run before the day-ahead scheduling gate.

Models (Supplementary Table S2):
  1. Persistence-24h                       naive baseline
  2. Ridge regression                      linear baseline
  3. ANN (two hidden layers, 64/32)        nonlinear baseline
  4. XGBoost
  5. Hybrid = equal-weight ensemble of Ridge and XGBoost (used downstream)

Inputs : feat_train.csv, feat_test.csv, profiles.npz (01_prepare_data.py)
Outputs: forecast_results.csv, pred_series.csv;
         profiles.npz gains W_WF-21_fc and S_WF-21_fc, the forecast-based profile and surplus of WF-21
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vppgh.case import EXPORT_LIMIT  # noqa: E402
from vppgh.paths import OUT  # noqa: E402

CAP = 29.97  # largest hourly output of the metered WF-21 series in 2025 [MW]; the errors are normalized by it
# (the metered series covers a subset of the plant's units, so the nameplate rating would understate them)
INST = 40.0  # capacity of WF-21 on the study network [MW]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="smaller models, for a test run (results differ)")
    a = ap.parse_args()
    np.random.seed(42)

    train = pd.read_csv(f"{OUT}/feat_train.csv", index_col=0, parse_dates=True)
    test = pd.read_csv(f"{OUT}/feat_test.csv", index_col=0, parse_dates=True)
    feats = [c for c in train.columns if c != "y"]
    print(f"{len(feats)} day-ahead features:", feats)

    res = []

    def metrics(y, p, name):
        y, p = np.asarray(y), np.clip(np.asarray(p), 0, None)
        mae = np.mean(np.abs(y - p))
        rmse = np.sqrt(np.mean((y - p) ** 2))
        r2 = 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)
        print(f"{name:22s} MAE={mae:6.3f}  RMSE={rmse:6.3f}  nMAE={mae/CAP*100:5.2f}%  R2={r2:6.3f}")
        res.append(dict(model=name, MAE=mae, RMSE=rmse, nMAE=mae / CAP * 100, R2=r2))
        return np.clip(p, 0, None)

    Xtr, ytr = train[feats].values, train["y"].values
    Xte, yte = test[feats].values, test["y"].values
    sc = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)

    # 1. Persistence-24h
    metrics(yte, test["lag24"].values, "Persistence-24h")

    # 2. Ridge
    rg = Ridge(alpha=1.0).fit(Xtr_s, ytr)
    metrics(yte, rg.predict(Xte_s), "Ridge")

    # 3. ANN (MLP 64/32)
    mlp = MLPRegressor(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        learning_rate_init=1e-3,
        max_iter=10 if a.quick else 60,
        batch_size=256,
        early_stopping=True,
        n_iter_no_change=6,
        random_state=42,
    )
    mlp.fit(Xtr_s, ytr)
    metrics(yte, mlp.predict(Xte_s), "ANN (MLP 64/32)")

    # 4. XGBoost
    # tree_method='exact' avoids the histogram binning that differs between XGBoost builds and n_jobs=1
    # removes the dependence on thread order. Both matter because the day-ahead surplus
    # max(forecast - E_i, 0) is a threshold function of the forecast: shifts below 0.1 MW change the
    # day-ahead volumes noticeably.
    bst = xgb.XGBRegressor(
        n_estimators=40 if a.quick else 600,
        max_depth=6,
        learning_rate=0.04,
        subsample=0.9,
        colsample_bytree=0.8,
        tree_method="exact",
        n_jobs=1,
        random_state=42,
        seed=42,
    )
    bst.fit(Xtr, ytr)
    metrics(yte, bst.predict(Xte), "XGBoost")

    # 5. Hybrid = equal-weight ensemble of Ridge and XGBoost
    p_rg = np.clip(rg.predict(Xte_s), 0, None)
    p_hyb = metrics(yte, 0.5 * p_rg + 0.5 * np.clip(bst.predict(Xte), 0, None), "Hybrid Ridge+XGB")

    pd.DataFrame(res).to_csv(f"{OUT}/forecast_results.csv", index=False)
    pd.DataFrame({"y": yte, "p_hyb": p_hyb, "p_pers": test["lag24"].values}, index=test.index).to_csv(
        f"{OUT}/pred_series.csv"
    )

    # forecast-based profile of WF-21 on the study network, for the two-stage comparison -------
    # (the forecast is scaled by the largest metered output CAP; the metered profile of 01_prepare_data.py
    # is scaled by the nameplate rating)
    d = dict(np.load(f"{OUT}/profiles.npz"))
    prof = np.clip(p_hyb, 0, None) / CAP * INST
    T = len(d["W_WF-14a"])
    if len(prof) < T:
        prof = np.concatenate([np.full(T - len(prof), prof[:24].mean()), prof])
    d["W_WF-21_fc"] = prof[:T]
    d["S_WF-21_fc"] = np.clip(d["W_WF-21_fc"] - EXPORT_LIMIT["WF-21"], 0, None)
    np.savez(f"{OUT}/profiles.npz", **d)
    print(
        f"\nsurplus of WF-21 from the forecast = {d['S_WF-21_fc'].sum()/1000:.2f} GWh/yr "
        f"(metered {d['S_WF-21'].sum()/1000:.2f})"
    )
    print("Table S2 -> forecast_results.csv")


if __name__ == "__main__":
    main()
