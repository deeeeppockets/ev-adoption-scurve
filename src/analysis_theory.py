"""Analysis 3: the ODE behind the S-curve (course Chapters 3 and 7).

3a. Symbolic checks (sympy) of the maths used everywhere else in the project:
    - the logistic formula solves dP/dt = r P (1 - P/K)   (separable equation, Ch 3)
    - the equilibria are P = 0 and P = K, and their stability follows from
      the sign of f'(P) at each one                        (linearization, Ch 7)
    - the inflection P'' = 0 happens at P = K/2, i.e. at t = t0
3b. Figure 5:
    (a) slope field of the fitted Norway ODE with its solution curve and the data (Ch 3)
    (b) data test of the ODE itself: yearly growth against share for every market whose
        fitted ceiling is not stuck at its lower bound, rescaled so the logistic ODE
        predicts the single parabola y = x(1 - x), with the phase line (Ch 7)

Run from the repo root:  python src/analysis_theory.py
Needs results/fit_parameters.csv from src/analysis_fit.py.
Outputs:
    results/ode_checks.txt          the symbolic checks, in words
    results/phase_bins.csv          median rescaled growth per share bin vs the parabola
    figures/fig5_ode.pdf            slope field + phase plot
"""
import numpy as np
import pandas as pd
import sympy as sp
import matplotlib.pyplot as plt

from models import load_countries, logistic, series
from style import AQUA, BLUE, GRID, INK, INK2, ORANGE, ROOT, save


def symbolic_checks():
    t, t0, P = sp.symbols("t t_0 P", real=True)
    r, K = sp.symbols("r K", positive=True)

    f = r * P * (1 - P / K)                       # right-hand side of the ODE
    sol = K / (1 + sp.exp(-r * (t - t0)))         # claimed solution

    residual = sp.simplify(sp.diff(sol, t) - f.subs(P, sol))
    equilibria = sp.solve(sp.Eq(f, 0), P)
    fprime = sp.diff(f, P)
    slopes = {str(e): sp.simplify(fprime.subs(P, e)) for e in equilibria}
    at_t0 = sp.simplify(sol.subs(t, t0))
    second = sp.simplify(sp.diff(sol, t, 2).subs(t, t0))
    # P'' = f'(P) * P' along a solution, so P'' = 0 where f'(P) = 0
    p_inflect = sp.solve(sp.Eq(fprime, 0), P)

    # separation of variables, step by step
    pf = sp.apart(1 / (P * (1 - P / K)), P)

    lines = [
        "Symbolic checks for the logistic ODE  dP/dt = f(P) = r P (1 - P/K)",
        "",
        "1. Separation of variables (Ch 3)",
        f"   partial fractions: 1 / (P (1 - P/K)) = {pf}",
        "   integrate both sides: ln P - ln(K - P) = r t + C  =>  P/(K - P) = A e^(r t)",
        "   solve for P and write A = e^(-r t0):  P(t) = K / (1 + e^(-r (t - t0)))",
        f"   check: P'(t) - f(P(t)) simplifies to {residual}",
        "   (dividing by P(1 - P/K) loses the constant solutions P = 0 and P = K; see 2.)",
        "",
        "2. Equilibria and stability (Ch 7, one-dimensional case)",
        f"   f(P) = 0  =>  P = {equilibria}",
        f"   f'(P) = {sp.simplify(fprime)}",
    ]
    for e, s in slopes.items():
        kind = "unstable (nearby solutions move away)" if s.is_positive else \
               "stable (nearby solutions move towards it)"
        lines.append(f"   f'({e}) = {s}  ->  {kind}")
    lines += [
        "   near P = K: write u = P - K, then u' ~ -r u, so u = u0 e^(-r t):",
        "   the gap to the ceiling closes exponentially at rate r.",
        "   near P = 0: P' ~ r P, so P ~ P0 e^(r t): early adoption is pure exponential growth,",
        "   which is why K cannot be estimated from early data (see the README).",
        "",
        "3. Inflection",
        f"   P(t0) = {at_t0}",
        f"   P''(t0) = {second}",
        f"   P'' = f'(P) P' is zero where f'(P) = 0, i.e. at P = {p_inflect}",
    ]
    assert residual == 0 and second == 0 and sp.simplify(at_t0 - K / 2) == 0
    assert slopes["0"] == r and slopes["K"] == -r
    return "\n".join(lines)


def yearly_growth(d, fits):
    """Observed yearly change against the share at the midpoint of the year pair,
    rescaled by each market's fitted K and r: x = P/K, y = (dP/dt)/(r K).
    The logistic ODE predicts y = x (1 - x) for every market."""
    rows = []
    ok = fits[fits.past_inflection & ~fits.K_at_lower_bound]
    for _, f in ok.iterrows():
        t, y = series(d, f.country)
        for i in range(len(t) - 1):
            if t[i + 1] - t[i] != 1:
                continue
            rows.append(dict(country=f.country,
                             x=0.5 * (y[i] + y[i + 1]) / f.K,
                             y=(y[i + 1] - y[i]) / (f.r * f.K)))
    return pd.DataFrame(rows), len(ok)


def slope_field(ax, d, fits, country="Norway"):
    f = fits.set_index("country").loc[country]
    K, r, t0 = f.K, f.r, f.t0
    T, Pg = np.meshgrid(np.linspace(2010, 2030, 21), np.linspace(0, 125, 16))
    dP = r * Pg * (1 - Pg / K)
    # unit-length segments in screen proportions (x span 20 yr, y span 125 pp)
    sx, sy = 20.0, 125.0
    L = np.hypot(1 / sx, dP / sy)
    ax.quiver(T, Pg, (1 / sx) / L, (dP / sy) / L, angles="uv", pivot="mid",
              color=INK2, alpha=0.45, width=0.0028, headwidth=0, headlength=0,
              headaxislength=0, scale=38)

    tt = np.linspace(2010, 2030, 400)
    for shift in (-4, 4):  # other solutions of the same ODE
        ax.plot(tt, logistic(tt, K, r, t0 + shift), color=BLUE, lw=1, alpha=0.45)
    # a solution starting above the ceiling (not possible for a share, shown for the
    # mathematics): P = K / (1 + c e^(-r(t - 2010))) with P(2010) = K + 20
    c = K / (K + 20) - 1
    ax.plot(tt, K / (1 + c * np.exp(-r * (tt - 2010))), color=BLUE, lw=1, alpha=0.45)
    ax.plot(tt, logistic(tt, K, r, t0), color=BLUE, lw=2.2, label=f"Fitted solution ({country})")
    t, y = series(d, country)
    ax.scatter(t, y, s=16, color=INK, zorder=4, label="Observed")

    ax.axhline(K, color=AQUA, lw=1.8)
    ax.axhline(0, color=ORANGE, lw=1.8, ls="--")
    ax.text(2030.3, K, f"P = K = {K:.0f}%\nstable", color=AQUA, va="center", fontsize=8)
    ax.text(2030.3, 0, "P = 0\nunstable", color=ORANGE, va="center", fontsize=8)
    ax.set_xlim(2010, 2030)
    ax.set_xticks(range(2010, 2031, 5))
    ax.set_ylim(-4, 125)
    ax.set_xlabel("Year")
    ax.set_ylabel("EV share of new car sales, P (%)")
    ax.set_title(f"(a) Slope field of dP/dt = {r:.2f} P (1 − P/{K:.0f})", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8)


def phase_plot(ax, g, n_markets):
    ax.scatter(g.x, g.y, s=12, color=INK2, alpha=0.55, lw=0,
               label=f"Observed yearly change, {n_markets} markets")
    xx = np.linspace(-0.05, 1.15, 300)
    ax.plot(xx, xx * (1 - xx), color=BLUE, lw=2.2, label="Logistic ODE: y = x(1 − x)")
    ax.axhline(0, color=INK2, lw=0.8)

    # phase line on the x-axis
    for a, b in ((0.08, 0.42), (0.58, 0.92)):
        ax.annotate("", xy=(b, 0), xytext=(a, 0),
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.4))
    ax.annotate("", xy=(1.03, 0), xytext=(1.13, 0),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.4))
    ax.scatter([0], [0], s=70, facecolor="white", edgecolor=ORANGE, lw=2, zorder=5)
    ax.scatter([1], [0], s=70, facecolor=AQUA, edgecolor=AQUA, lw=2, zorder=5)
    ax.text(0, -0.05, "x = 0\nunstable", color=ORANGE, ha="center", va="top", fontsize=8)
    ax.text(1, -0.05, "x = 1 (P = K)\nstable", color=AQUA, ha="center", va="top", fontsize=8)
    ax.axvline(0.5, color=INK2, lw=0.8, ls=":")
    ax.text(0.52, 0.60, "fastest growth at P = K/2 (t = t₀)", ha="left", fontsize=8, color=INK2)

    ax.set_xlim(-0.1, 1.18)
    ax.set_ylim(-0.3, 0.68)
    ax.set_xlabel("Share relative to ceiling, x = P / K")
    ax.set_ylabel("Yearly growth, y = (dP/dt) / (rK)")
    ax.set_title("(b) Phase plot: growth rate against share", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8)


def main():
    text = symbolic_checks()
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "ode_checks.txt").write_text(text + "\n", encoding="utf-8")
    print(text)

    d = load_countries()
    fits = pd.read_csv(ROOT / "results" / "fit_parameters.csv")
    g, n = yearly_growth(d, fits)

    # how well does the parabola describe the rescaled data?
    resid = g.y - g.x * (1 - g.x)
    r2 = 1 - np.sum(resid ** 2) / np.sum((g.y - g.y.mean()) ** 2)
    print(f"\nPhase plot: {len(g)} yearly changes from {n} markets; "
          f"R^2 of y = x(1 - x) = {r2:.2f}")

    # binned medians: does the typical growth follow the parabola?
    edges = np.linspace(0, 1, 11)
    g["bin_mid"] = pd.cut(g.x, edges, include_lowest=True,
                          labels=(edges[:-1] + edges[1:]) / 2).astype(float)
    bins = g.groupby("bin_mid").y.agg(n="count", median_growth="median").reset_index()
    bins["logistic_prediction"] = bins.bin_mid * (1 - bins.bin_mid)
    bins["difference"] = bins.median_growth - bins.logistic_prediction
    bins.round(4).to_csv(ROOT / "results" / "phase_bins.csv", index=False)
    print(bins.round(3).to_string(index=False))
    print(f"largest gap between binned median and parabola: {bins.difference.abs().max():.3f}")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.9), gridspec_kw=dict(wspace=0.38))
    slope_field(a1, d, fits)
    phase_plot(a2, g, n)
    save(fig, "fig5_ode")


if __name__ == "__main__":
    main()
