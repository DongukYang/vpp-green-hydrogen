"""Synthetic inputs for a quick run without the open data.

The series have the layout of the real inputs (hourly generation of four sites from January 2022 to April
2026, daily weather of the WF-21 station) and roughly their capacity factors, but they are random numbers:
results obtained with them are not those of the paper. They let every script run end to end in a few
minutes, for testing an installation or a change of the code.
"""

import numpy as np
import pandas as pd
from scipy.signal import lfilter
from scipy.stats import norm

# site: (Weibull scale of the wind speed [m/s], shape, nameplate rating [MW], metered share of the rating)
_SITES = {
    "WF-21": (5.3, 1.9, 50.0, 0.65),
    "WF-9": (7.6, 2.0, 20.0, 0.97),
    "WF-14a": (6.2, 2.0, 12.0, 0.88),
    "WF-14b": (6.2, 2.0, 8.0, 0.10),
}
NAMEPLATE = {site: v[2] for site, v in _SITES.items()}
_V_IN, _V_RATED, _V_OUT = 3.0, 12.5, 25.0  # generic power curve [m/s]


def _ar1(rng, n, phi):
    """Unit-variance first-order autoregressive series."""
    return lfilter([np.sqrt(1.0 - phi**2)], [1.0, -phi], rng.standard_normal(n))


def make(seed=2026, start="2022-01-01", end="2026-04-30 23:00"):
    """Return (wind, daily): hourly generation [MW] per site and the daily weather features of the WF-21 station."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, end, freq="h")
    n = len(idx)
    season = 1.0 + 0.22 * np.cos(2 * np.pi * (idx.dayofyear.values - 15) / 365.0)  # windier in winter
    diurnal = 1.0 + 0.06 * np.cos(2 * np.pi * (idx.hour.values - 15) / 24.0)
    regional = _ar1(rng, n, 0.985)  # weather systems, days
    wind, speed = {}, {}
    for site, (scale, shape, rating, share) in _SITES.items():
        z = 0.78 * regional + 0.626 * _ar1(rng, n, 0.93)  # local variation, hours
        v = scale * season * diurnal * (-np.log1p(-norm.cdf(z).clip(0, 1 - 1e-12))) ** (1.0 / shape)
        p = np.clip((v**3 - _V_IN**3) / (_V_RATED**3 - _V_IN**3), 0.0, 1.0)
        p[v > _V_OUT] = 0.0
        wind[site], speed[site] = rating * share * p, v
    wind = pd.DataFrame(wind, index=idx)
    wind.index.name = "datetime"
    wind.loc[:"2023-11-30 23:00", "WF-9"] = np.nan  # site metered from December 2023

    # daily station weather of the WF-21 site
    v10 = pd.Series(0.55 * speed["WF-21"], index=idx)  # anemometer height
    days = v10.resample("D")
    d = pd.DataFrame(index=days.mean().index)
    nd = len(d)
    doy = d.index.dayofyear.values
    d["temp"] = 12.5 + 11.5 * np.cos(2 * np.pi * (doy - 205) / 365.0) + 2.5 * _ar1(rng, nd, 0.7)
    d["hum"] = np.clip(72 + 9 * _ar1(rng, nd, 0.6), 30, 100)
    d["ws"] = np.clip(days.mean().values + 0.3 * rng.standard_normal(nd), 0.1, None)
    d["ws_max"] = np.clip(days.max().values + 0.3 * rng.standard_normal(nd), 0.1, None)
    ang = np.cumsum(0.6 * rng.standard_normal(nd)) + 2 * np.pi * rng.random()
    d["wd_sin"], d["wd_cos"] = 0.8 * np.sin(ang), 0.8 * np.cos(ang)
    d["precip"] = np.where(rng.random(nd) < 0.3, rng.gamma(0.8, 9.0, nd), 0.0)
    d.index.name = "date"
    return wind, d
