"""Analysis 2: can the logistic S-curve forecast EV adoption in advance?

Rolling-origin test. For every country and every cutoff year c = 2015 ... 2022:
    1. fit the logistic model using only data up to c;
    2. forecast the share in year c + H (H = 3 years ahead by default);
    3. do the same with a naive benchmark: the straight line through the last
       3 observed years;
    4. compare both forecasts with what actually happened.

Each forecast is then labelled by the market's adoption stage at the cutoff,
measured as c - t0, where t0 is the inflection year from the full-data fit in
analysis 1 (a hindsight label, used only to group forecasts, never to make them).

Run from the repo root:  python src/analysis_forecast.py   (after analysis_fit.py)
Outputs:
    results/forecast_errors.csv        one row per country x cutoff x horizon
    results/forecast_by_stage.csv      error summary per stage group (H = 3)
    results/forecast_by_horizon.csv    robustness: same summary for H = 1, 2, 3
    results/country_win_rate.csv       per country: share of forecasts the S-curve won
    figures/fig3_forecast_by_stage.pdf
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from models import fit_logistic, load_countries, logistic, naive_forecast, series
from style import BLUE, INK, INK2, ORANGE, ROOT, save

CUTOFFS = range(2015, 2025)
HORIZONS = (1, 2, 3)
MAIN_H = 3
MIN_POINTS = 6

STAGES = ["Never passed t₀\n(by 2025)", "4+ years\nbefore t₀", "2–4 years\nbefore t₀",
          "0–2 years\nbefore t₀", "After t₀"]


def stage_group(stage, past):
    if not past:
        return STAGES[0]
    if stage < -4:
        return STAGES[1]
    if stage < -2:
        return STAGES[2]
    if stage < 0:
        return STAGES[3]
    return STAGES[4]


def rolling_forecasts(d, fits):
    f_idx = fits.set_index("country")
    rows = []
    for c in d.entity.unique():
        t_all, y_all = series(d, c)
        t0_full, past = f_idx.loc[c, "t0"], bool(f_idx.loc[c, "past_inflection"])
        for cut in CUTOFFS:
            t, y = series(d, c, cut)
            if len(t) < MIN_POINTS:
                continue
            p = fit_logistic(t, y)
            for h in HORIZONS:
                target = cut + h
                if target not in t_all:
                    continue
                actual = y_all[t_all == target][0]
                f_log = float(logistic(target, *p))
                f_nai = float(naive_forecast(t, y, [target])[0])
                stage = cut - t0_full
                rows.append(dict(
                    country=c, cutoff=cut, horizon=h, target_year=target,
                    share_at_cutoff=y[-1], actual=actual,
                    forecast_logistic=f_log, forecast_naive=f_nai,
                    abs_err_logistic=abs(f_log - actual), abs_err_naive=abs(f_nai - actual),
                    stage_years=stage if past else np.nan,
                    stage_group=stage_group(stage, past).replace("\n", " "),
                ))
    f = pd.DataFrame(rows)
    f["logistic_wins"] = f.abs_err_logistic < f.abs_err_naive
    return f


def summarise(f):
    g = f.groupby("stage_group", sort=False)
    out = g.agg(
        n=("abs_err_logistic", "size"),
        median_err_logistic=("abs_err_logistic", "median"),
        median_err_naive=("abs_err_naive", "median"),
        q25_logistic=("abs_err_logistic", lambda x: x.quantile(.25)),
        q75_logistic=("abs_err_logistic", lambda x: x.quantile(.75)),
        q25_naive=("abs_err_naive", lambda x: x.quantile(.25)),
        q75_naive=("abs_err_naive", lambda x: x.quantile(.75)),
        logistic_win_rate=("logistic_wins", "mean"),
    )
    order = [s.replace("\n", " ") for s in STAGES]
    return out.reindex([o for o in order if o in out.index])


def fig_stage(summary):
    fig, ax = plt.subplots(figsize=(8, 4.6))
    x = np.arange(len(summary))
    off = 0.14
    for dx, col, key, lab in [(-off, BLUE, "logistic", "Logistic S-curve"),
                              (off, ORANGE, "naive", "Naive 3-year trend")]:
        med = summary[f"median_err_{key}"].to_numpy()
        lo, hi = summary[f"q25_{key}"].to_numpy(), summary[f"q75_{key}"].to_numpy()
        ax.vlines(x + dx, lo, hi, color=col, lw=2, alpha=0.55)
        ax.scatter(x + dx, med, s=46, color=col, zorder=3, label=lab, edgecolor="white", lw=1)
    top = max(summary.q75_logistic.max(), summary.q75_naive.max())
    for i, (_, r) in enumerate(summary.iterrows()):
        ax.text(i, top * 1.07, f"S-curve wins\n{r.logistic_win_rate:.0%} of {int(r.n)}",
                ha="center", va="bottom", fontsize=7.5, color=INK2)
    ax.set_xticks(x)
    ax.set_xticklabels([s for s in STAGES if s.replace("\n", " ") in summary.index], fontsize=8)
    ax.set_ylim(0, top * 1.32)
    ax.set_ylabel(f"Absolute error of {MAIN_H}-year-ahead forecast\n(percentage points)")
    ax.set_xlabel("Market's adoption stage when the forecast was made")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title(f"Forecast error by adoption stage (dot = median, line = middle 50%)",
                 loc="left")
    fig.tight_layout()
    save(fig, "fig3_forecast_by_stage")


def main():
    d = load_countries(ROOT / "data/raw/electric-car-sales-share.csv")
    fits = pd.read_csv(ROOT / "results/fit_parameters.csv")
    f = rolling_forecasts(d, fits)
    f.round(4).to_csv(ROOT / "results/forecast_errors.csv", index=False)

    main_f = f[f.horizon == MAIN_H]
    summary = summarise(main_f)
    summary.round(3).to_csv(ROOT / "results/forecast_by_stage.csv")

    by_h = pd.concat({h: summarise(f[f.horizon == h]) for h in HORIZONS}, names=["horizon"])
    by_h.round(3).to_csv(ROOT / "results/forecast_by_horizon.csv")

    win = main_f.groupby("country").agg(
        n_forecasts=("logistic_wins", "size"),
        logistic_win_rate=("logistic_wins", "mean"),
        median_err_logistic=("abs_err_logistic", "median"),
        median_err_naive=("abs_err_naive", "median"))
    win.round(3).to_csv(ROOT / "results/country_win_rate.csv")

    fig_stage(summary)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    print(f"{len(main_f)} forecasts at H={MAIN_H} across {main_f.country.nunique()} countries; "
          f"S-curve wins {main_f.logistic_wins.mean():.0%} overall")
    print(summary[["n", "median_err_logistic", "median_err_naive", "logistic_win_rate"]].round(2))
    print("\nWin rate by horizon:")
    print(by_h["logistic_win_rate"].unstack(0).round(2))


if __name__ == "__main__":
    main()
