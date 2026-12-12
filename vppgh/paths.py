"""Folders of the repository and the site settings of the open-data files.

The repository holds code only. The open data are downloaded by the user into data/raw/ and described in
config/sites.toml (see data/README.md); both places are ignored by git.
"""

import os
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = Path(os.environ.get("VPPGH_RAW") or DATA / "raw")  # downloaded wind and weather records
CONFIG = ROOT / "config"

# Everything the scripts write goes to results/ (ignored by git).
# VPPGH_RESULTS redirects it, e.g. to keep the quick run on synthetic data apart from a full run.
RESULTS = Path(os.environ.get("VPPGH_RESULTS") or ROOT / "results").resolve()
RESULTS.mkdir(parents=True, exist_ok=True)
OUT = str(RESULTS)


def site_config():
    """Names and ratings of the four plants in the open-data files, read from config/sites.toml.

    Returns (plants, nameplate, station): plants maps the plant name in the generation file to the site
    label of the paper, nameplate gives the rating [MW] of each site, station is the weather station of
    the WF-21 site.
    """
    p = Path(os.environ.get("VPPGH_SITES") or CONFIG / "sites.toml")
    if not p.exists():
        sys.exit(
            "config/sites.toml not found.\n"
            "Copy config/sites.example.toml to config/sites.toml and enter the plant names, ratings and the\n"
            "station name of the downloaded files (see data/README.md), or use the synthetic inputs:\n"
            "    python market/01_prepare_data.py --synthetic"
        )
    with open(p, "rb") as f:
        cfg = tomllib.load(f)
    plants = {name: label for label, name in cfg["plants"].items()}
    nameplate = {label: float(v) for label, v in cfg["nameplate_mw"].items()}
    if min(nameplate.values()) <= 0:
        sys.exit(f"{p}: enter the nameplate rating [MW] of each plant under [nameplate_mw]")
    return plants, nameplate, cfg["weather"]["station"]
