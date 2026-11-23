"""Analysis 1: does the logistic S-curve describe EV adoption in hindsight?

1a. Fit the logistic and exponential models to every country's full 2010-2025
    series and compare them with RMSE and AIC.
1b. Refit the logistic model on expanding windows (data up to 2015, 2016, ..., 2025)
    and track how the ceiling estimate K converges relative to the inflection year.

Run from the repo root:  python src/analysis_fit.py
Outputs:
    results/fit_parameters.csv     one row per country
    results/k_convergence.csv      K estimate per country per data cutoff
    figures/fig1_fits.pdf          logistic vs exponential, 9 markets
    figures/fig2_k_convergence.pdf K estimate vs years relative to inflection
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from models import (aic, exponential, fit_exponential, fit_logistic, load_countries,
                    logistic, series)
from style import AQUA, BLUE, GRID, INK, INK2, ORANGE, ROOT, save

LAST_YEAR = 2025
MIN_POINTS = 6


def past_inflection(K, t0):
    """A market counts as past its inflection if the full-data fit puts t0 before
    the last observed year and K is not stuck at the 100 % upper bound."""
    return (t0 < LAST_YEAR) and (K < 99.9)


def fit_all(d):
    rows = []
    for c in d.entity.unique():
        t, y = series(d, c)
        K, r, t0 = fit_logistic(t, y)
        a, b = fit_exponential(t, y)
        yl, ye = logistic(t, K, r, t0), exponential(t, a, b)
        aic_l, aic_e = aic(y, yl, 3), aic(y, ye, 2)
        rows.append(dict(
            country=c, n_years=len(t), share_2025=y[-1],
            K=K, r=r, t0=t0,
            K_at_lower_bound=bool(np.isclose(K, y.max(), atol=0.05)),
            past_inflection=past_inflection(K, t0),
            rmse_logistic=np.sqrt(np.mean((y - yl) ** 2)),
            rmse_exponential=np.sqrt(np.mean((y - ye) ** 2)),
            aic_logistic=aic_l, aic_exponential=aic_e,
            delta_aic=aic_e - aic_l,  # > 2: logistic clearly better
        ))
    return pd.DataFrame(rows).sort_values("t0").reset_index(drop=True)


def k_convergence(d, fits):
    rows = []
    for _, f in fits[fits.past_inflection].iterrows():
        for cut in range(2015, LAST_YEAR + 1):
            t, y = series(d, f.country, cut)
            if len(t) < MIN_POINTS:
                continue
            K_cut = fit_logistic(t, y)[0]
            rows.append(dict(country=f.country, cutoff=cut, K_estimate=K_cut, K_final=f.K,
                             years_from_inflection=cut - f.t0, K_ratio=K_cut / f.K))
    return pd.DataFrame(rows)


def fig_fits(d, fits):
    markets = ["Norway", "Sweden", "Netherlands", "China", "United Kingdom",
               "Germany", "France", "United States", "India"]
    fig, axes = plt.subplots(3, 3, figsize=(10, 8.2))
    tt = np.linspace(2010, LAST_YEAR, 200)
    for ax, c in zip(axes.flat, markets):
        t, y = series(d, c)
        f = fits.set_index("country").loc[c]
        a, b = fit_exponential(t, y)
        ytop = max(y.max() * 1.3, 2)
        ax.plot(tt, exponential(tt, a, b), color=ORANGE, lw=1.6, ls="--", label="Exponential fit")
        ax.plot(tt, logistic(tt, f.K, f.r, f.t0), color=BLUE, lw=2, label="Logistic fit")
        ax.scatter(t, y, s=14, color=INK, zorder=3, label="Observed")
        if f.past_inflection:
            ax.axvline(f.t0, color=INK2, lw=0.8, ls=":")
            ax.text(f.t0 - 0.3, ytop * 0.93, f"t₀ = {f.t0:.1f}", ha="right", va="top",
                    fontsize=7.5, color=INK2)
        ax.set_ylim(0, ytop)
        ax.set_xlim(2009.5, 2025.5)
        ax.set_xticks([2010, 2015, 2020, 2025])
        ax.set_title(c, loc="left")
        k_txt = f"K ≈ {f.K:.0f}%" if f.past_inflection else "K not identified"
        ax.text(0.03, 0.80, f"{k_txt}\nΔAIC = {f.delta_aic:+.1f}", transform=ax.transAxes,
                fontsize=7.5, color=INK2, va="top")
    for ax in axes[:, 0]:
        ax.set_ylabel("EV share of new car sales (%)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("Logistic vs exponential fit, full 2010–2025 data", y=1.035,
                 fontsize=12, fontweight="bold", color=INK)
    fig.text(0.5, -0.01, "ΔAIC = AIC(exponential) − AIC(logistic); above 2 favours the logistic. "
             "Each panel has its own y-scale. Source: OWID / IEA.",
             ha="center", fontsize=7.5, color=INK2)
    fig.tight_layout()
    save(fig, "fig1_fits")


def fig_k(kc):
    highlight = {"Norway": AQUA, "China": BLUE, "United Kingdom": ORANGE}
    fig, ax = plt.subplots(figsize=(8, 4.8))
    xmin, xmax = kc.years_from_inflection.min() - 0.5, kc.years_from_inflection.max() + 0.5
    ax.axvspan(xmin, 0, color=GRID, alpha=0.45, lw=0)
    ax.axhspan(0.8, 1.2, color=BLUE, alpha=0.08, lw=0)
    first = True
    for c, g in kc.groupby("country"):
        if c not in highlight:
            ax.plot(g.years_from_inflection, g.K_ratio, color="#b9b8b2", lw=0.8, zorder=1,
                    label="Other markets past inflection" if first else None)
            first = False
    for c, col in highlight.items():
        g = kc[kc.country == c]
        ax.plot(g.years_from_inflection, g.K_ratio, color=col, lw=2.2, marker="o", ms=4,
                zorder=3, label=c)
    ax.axhline(1, color=INK, lw=1)
    ax.axvline(0, color=INK2, lw=0.8, ls=":")
    ax.set_yscale("log")
    ticks = [0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8]
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{t:g}×" for t in ticks])
    ax.minorticks_off()
    ax.set_ylim(0.007, 14)
    ax.set_xlim(xmin, xmax)
    ax.set_xlabel("Last year of data used, relative to the market's inflection year t₀ (years)")
    ax.set_ylabel("Estimated K ÷ final K (log scale)")
    ax.text(-0.3, 10, "← before inflection", ha="right", va="top", fontsize=8.5, color=INK2)
    ax.text(0.3, 10, "after inflection →", ha="left", va="top", fontsize=8.5, color=INK2)
    ax.text(xmax - 0.2, 1.25, "±20% band", ha="right", va="bottom", fontsize=7.5, color=INK2)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Estimated saturation ceiling K, by how much data the fit had seen", loc="left")
    fig.tight_layout()
    save(fig, "fig2_k_convergence")


def main():
    d = load_countries(ROOT / "data/raw/electric-car-sales-share.csv")
    fits = fit_all(d)
    kc = k_convergence(d, fits)
    (ROOT / "results").mkdir(exist_ok=True)
    fits.round(4).to_csv(ROOT / "results/fit_parameters.csv", index=False)
    kc.round(4).to_csv(ROOT / "results/k_convergence.csv", index=False)
    fig_fits(d, fits)
    fig_k(kc)

    n = len(fits)
    better = (fits.delta_aic > 2).sum()
    pi = fits[fits.past_inflection]
    print(f"Countries: {n} | logistic better by AIC (>2): {better}")
    print(f"Past inflection: {len(pi)} | logistic better among them: {(pi.delta_aic > 2).sum()}")
    print(f"Not past inflection: {n - len(pi)} | logistic better among them: "
          f"{(fits[~fits.past_inflection].delta_aic > 2).sum()}")
    before, after = kc[kc.years_from_inflection < 0], kc[kc.years_from_inflection >= 0]
    for name, part in [("before t0", before), ("after t0", after)]:
        dev = np.abs(np.log(part.K_ratio))
        print(f"K estimate {name}: n={len(part)}, median |K/K_final - 1| = "
              f"{np.median(np.abs(part.K_ratio - 1)):.2f}, within ±20%: {(np.abs(part.K_ratio-1) <= .2).mean():.0%}")


if __name__ == "__main__":
    main()
