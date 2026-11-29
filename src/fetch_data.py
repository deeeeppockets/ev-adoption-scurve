"""Download the datasets used in this project.

1. EV sales share - Our World in Data, "Share of new cars sold that are electric",
   which republishes the IEA Global EV Outlook / Global EV Data Explorer.
   "Electric" = battery-electric (BEV) + plug-in hybrid (PHEV) cars.
2. Country borders - Natural Earth 1:50m admin-0 countries (public domain),
   used only for the world map (src/make_map.py).

Usage (from the repo root):
    python src/fetch_data.py

Writes both files to data/raw/. Frozen copies are committed to the repo so the
results are reproducible even if the sources update.
"""
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
SOURCES = {
    "electric-car-sales-share.csv": (
        "https://ourworldindata.org/grapher/electric-car-sales-share.csv"
        "?v=1&csvType=full&useColumnShortNames=true"
    ),
    "ne_50m_admin_0_countries.geojson": (
        "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/"
        "geojson/ne_50m_admin_0_countries.geojson"
    ),
}


def download(url: str, out: Path) -> None:
    req = Request(url, headers={"User-Agent": "ev-adoption-scurve (student project)"})
    with urlopen(req, timeout=120) as resp:
        out.write_bytes(resp.read())
    print(f"Saved {out.name} ({out.stat().st_size / 1e3:.0f} kB)")


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        download(url, RAW / name)

    df = pd.read_csv(RAW / "electric-car-sales-share.csv")
    expected = {"entity", "code", "year", "ev_sales_share"}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"Unexpected schema, missing columns: {missing}")
    print(f"EV data: {len(df)} rows | years {df.year.min()}-{df.year.max()} | "
          f"entities: {df.entity.nunique()}")


if __name__ == "__main__":
    main()
