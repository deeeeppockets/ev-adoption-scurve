"""Figure 4: world map of where the S-curve beat the naive trend.

Colour = share of a country's 3-year-ahead forecasts (analysis 2) in which the
logistic S-curve was closer to the truth than the naive 3-year trend.
50 % (grey) = no better than a coin flip; blue = S-curve usually better;
red = straight line usually better. Hatched = fewer than 5 forecasts.

Run from the repo root (after analysis_forecast.py):  python src/make_map.py
Needs data/raw/ne_50m_admin_0_countries.geojson (downloaded by fetch_data.py).
Output: figures/fig4_win_rate_map.pdf
"""
import geopandas as gpd
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Patch

from style import INK, INK2, ROOT, SURFACE, save

MIN_FORECASTS = 5
NO_DATA = "#cfcec8"  # darker than the 50 % midpoint so "no data" never reads as "coin flip"
CMAP = LinearSegmentedColormap.from_list(
    "diverging", ["#8f1d1c", "#e34948", "#f0efec", "#2a78d6", "#123f7a"])
NORM = TwoSlopeNorm(vmin=0, vcenter=0.5, vmax=1)


def load():
    win = pd.read_csv(ROOT / "results/country_win_rate.csv")
    codes = (pd.read_csv(ROOT / "data/raw/electric-car-sales-share.csv")
             .drop_duplicates("entity").set_index("entity").code)
    win["code"] = win.country.map(codes)
    world = gpd.read_file(ROOT / "data/raw/ne_50m_admin_0_countries.geojson")[["ADM0_A3", "geometry"]]
    world = world[world.ADM0_A3 != "ATA"]  # drop Antarctica
    return world.merge(win, left_on="ADM0_A3", right_on="code", how="left")


def draw(ax, gdf):
    gdf[gdf.logistic_win_rate.isna()].plot(ax=ax, color=NO_DATA, edgecolor=SURFACE, lw=0.3)
    has = gdf[gdf.logistic_win_rate.notna()]
    has.plot(ax=ax, column="logistic_win_rate", cmap=CMAP, norm=NORM, edgecolor=SURFACE, lw=0.4)
    few = has[has.n_forecasts < MIN_FORECASTS]
    if len(few):
        few.plot(ax=ax, facecolor="none", edgecolor=INK2, hatch="////", lw=0)
    ax.set_axis_off()


def main():
    w = load()
    fig = plt.figure(figsize=(12, 5.6))
    ax_w = fig.add_axes([0.0, 0.12, 0.64, 0.76])
    ax_e = fig.add_axes([0.65, 0.12, 0.34, 0.76])
    draw(ax_w, w.to_crs("EPSG:8857"))          # Equal Earth projection
    draw(ax_e, w.to_crs("EPSG:3035"))          # Europe (LAEA)
    ax_e.set_xlim(2.5e6, 6.5e6)
    ax_e.set_ylim(1.4e6, 5.4e6)
    fig.text(0.655, 0.83, "Europe", fontsize=10, color=INK2)

    fig.text(0.01, 0.95, "Where did the S-curve beat a straight line?",
             fontsize=13, fontweight="bold", color=INK)
    fig.text(0.01, 0.875, "Share of each country's 3-year-ahead forecasts (cutoffs 2015–2022) in which the logistic "
             "S-curve was closer to the actual EV share\nthan the naive 3-year trend. "
             "Countries at exactly 50% (e.g. Germany, Spain) are the light grey midpoint.",
             fontsize=8.5, color=INK2)
    cax = fig.add_axes([0.06, 0.07, 0.28, 0.022])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=NORM, cmap=CMAP), cax=cax, orientation="horizontal")
    cb.set_ticks([0, .25, .5, .75, 1])
    cb.set_ticklabels(["0%", "25%", "50%\ncoin flip", "75%", "100%"])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8, colors=INK2, length=0)
    fig.text(0.06, 0.10, "← straight line usually better      S-curve usually better →",
             fontsize=8, color=INK2)
    fig.legend(handles=[Patch(facecolor=NO_DATA, label="No data / fewer than 10 years"),
                        Patch(facecolor="white", edgecolor=INK2, hatch="////",
                              label=f"Fewer than {MIN_FORECASTS} forecasts (treat with caution)")],
               loc="lower left", bbox_to_anchor=(0.40, 0.035), fontsize=8, ncol=1)
    fig.text(0.01, 0.005, "Data: Our World in Data / IEA Global EV Outlook. Borders: Natural Earth 1:50m.",
             fontsize=7, color=INK2)
    save(fig, "fig4_win_rate_map")

    has = w[w.logistic_win_rate.notna()].drop_duplicates("country")
    print(f"Countries mapped: {len(has)} | S-curve wins majority (>50%): "
          f"{(has.logistic_win_rate > .5).sum()} | exactly 50%: {(has.logistic_win_rate == .5).sum()}")


if __name__ == "__main__":
    main()
