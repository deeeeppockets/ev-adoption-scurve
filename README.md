# EV Adoption S-Curves

**Bonus point project for Adv Math for B&T - VUB**

**Website:** https://deeeeppockets.github.io/ev-adoption-scurve/

## Question

Can a logistic S-curve forecast electric-car adoption, or does it only describe it after the fact?

The logistic model comes from the ODE:

$$\frac{dP}{dt} = rP\left(1 - \frac{P}{K}\right) \quad\Rightarrow\quad P(t) = \frac{K}{1 + e^{-r(t - t_0)}}$$

The symbols are:

- $P$ - is the EV share of new car sales (%).
- $K$ - is the saturation ceiling.
- $r$ - is the growth rate.
- $t_0$ - is the inflection year. At $t_0$, $P = K/2$ and adoption grows fastest ($P'' = 0$).

## Data

| File | Source | Coverage |
|------|--------|----------|
| `data/raw/electric-car-sales-share.csv` | [Our World in Data: Share of new cars sold that are electric](https://ourworldindata.org/grapher/electric-car-sales-share), based on the IEA Global EV Outlook | 64 countries and regions, 2010–2025 |
| `data/raw/ne_50m_admin_0_countries.geojson` | [Natural Earth](https://www.naturalearthdata.com/) 1:50m country borders (public domain) | Used only for the world map |

"Electric" means battery-electric plus plug-in hybrid cars. The committed files are frozen copies; the EV data was retrieved on 2026-11-03.

The analyses use the 49 countries with at least 10 years of data running to 2025 (aggregates such as World and EU are excluded).

To re-download the data, run `python src/fetch_data.py`.

## Analyses

### 1. Hindsight fit (the control) - `src/analysis_fit.py`

- **1a. Model comparison.** Fit the logistic model and an exponential model $P(t) = a\,e^{b(t-2010)}$ to each country's full 2010–2025 series by least squares (`scipy.optimize.curve_fit`). Compare with RMSE and AIC $= n\ln(\text{RSS}/n) + 2k$. A difference $\Delta\text{AIC} = \text{AIC}_\text{exp} - \text{AIC}_\text{log} > 2$ counts as clear support for the logistic.
- **1b. Ceiling convergence.** Refit the logistic model on expanding windows (data up to 2015, 2016, … 2025) for every market whose full-data fit places $t_0$ before 2025. Plot each window's $K$ estimate divided by the final $K$ against how far that window ends before or after $t_0$.

Fitting bounds: $K$ between the highest share observed so far and 100 %; $r \in [0.01, 3]$; $t_0 \in [2000, 2060]$.

### 2. Forecast test - `src/analysis_forecast.py`

- For every country and cutoff year $c$ = 2015 … 2022, fit the logistic model on data up to $c$ only and forecast the share in year $c+3$.
- Benchmark: a naive forecast that extends the straight line through the last three observed years.
- Score both by absolute error in percentage points, and record which was closer.
- Group the 294 forecasts by the market's stage at the cutoff, $c - t_0$, using $t_0$ from the full-data fit in analysis 1. This label is used only to group results, never to make the forecasts.
- Robustness check: repeat for 1- and 2-year horizons (`results/forecast_by_horizon.csv`).

`src/make_map.py` maps each country's share of forecasts in which the S-curve beat the naive trend.

### 3. The ODE behind the curve - `src/analysis_theory.py`

This analysis connects the model to the course: solving the ODE (Chapter 3: separable equations, slope fields) and analysing its equilibria (Chapter 7: critical points and their stability, here in one dimension).

**3a. Deriving the S-curve by separation of variables.** Separate the variables and use partial fractions:

$$\frac{dP}{P\left(1 - P/K\right)} = r\,dt, \qquad \frac{1}{P\left(1 - P/K\right)} = \frac{1}{P} + \frac{1}{K - P}$$

Integrate both sides (for $0 < P < K$), then exponentiate:

$$\ln P - \ln(K - P) = rt + C \quad\Rightarrow\quad \frac{P}{K - P} = A\,e^{rt}, \quad A = e^{C}$$

Solve for $P$ and write $A = e^{-r t_0}$:

$$P = \frac{K A e^{rt}}{1 + A e^{rt}} = \frac{K}{1 + e^{-r(t - t_0)}}$$

Dividing by $P(1 - P/K)$ assumed $P \neq 0$ and $P \neq K$. Those are the two constant solutions $P(t) = 0$ and $P(t) = K$, which the division loses.

**3b. Equilibria and stability.** Write the ODE as $P' = f(P)$ with $f(P) = rP(1 - P/K)$, so $f'(P) = r(1 - 2P/K)$.

| Equilibrium | $f'$ there | Type | Near it |
|---|---|---|---|
| $P = 0$ | $f'(0) = r > 0$ | unstable | $P' \approx rP$, so $P \approx P_0 e^{rt}$: pure exponential growth |
| $P = K$ | $f'(K) = -r < 0$ | stable | with $u = P - K$: $u' \approx -ru$, so $u = u_0 e^{-rt}$: the gap to the ceiling closes at rate $r$ |

- Phase line: $P' > 0$ for $0 < P < K$ and $P' < 0$ for $P > K$, so every solution starting above 0 ends at $K$.
- Inflection: along a solution $P'' = f'(P)\,P'$, which is zero where $f'(P) = 0$, i.e. at $P = K/2$ (time $t_0$).
- Near the unstable equilibrium the linearized ODE $P' \approx rP$ does not contain $K$ at all. This is the identifiability problem of the findings below, seen from the ODE.

All of these steps are checked symbolically with `sympy` (`results/ode_checks.txt`).

**3c. Testing the ODE on the data (Figure 5).**

- (a) The slope field of Norway's fitted ODE, with the fitted solution, three other solutions and the data. Every solution, including one starting above the ceiling, approaches $P = K$.
- (b) For the 22 markets past their inflection whose ceiling is not stuck at its lower bound, the yearly change $P_{t+1} - P_t$ (an estimate of $dP/dt$ mid-year) against the mid-year share. Rescaled as $x = P/K$ and $y = (dP/dt)/(rK)$, the logistic ODE predicts that every market lies on the same parabola $y = x(1 - x)$. Median growth per band of $x$ is saved in `results/phase_bins.csv`.
- The rescaling uses each market's fitted $K$ and $r$, so this checks the *shape* the ODE predicts, not an independent estimate.

## Main findings

**Short answer: the S-curve describes EV adoption well in hindsight, but it does not forecast it better than a straight line, and it does worst exactly when a forecast would be most useful: in the years just before take-off ends.**

1. **In hindsight the logistic fits.** It beats the exponential ($\Delta\text{AIC} > 2$) in 33 of 49 countries: 32 of the 37 markets past their inflection, but only 1 of the 12 that have not reached it yet (Figure 1).
2. **The ceiling $K$ is unknowable until the inflection has passed.** With data ending before $t_0$, the median $K$ estimate is off by 94 % and only 2 % of estimates land within ±20 % of the final value (197 fits). After $t_0$ the median error drops to 10 % and 62 % land within ±20 % (136 fits) (Figure 2).
3. **As a forecaster, the S-curve loses to a straight line.** Across 294 three-year-ahead forecasts it was closer only 38 % of the time. It is worst 0–2 years before the inflection: median error 14.5 percentage points against 6.7 for the naive trend, winning only 30 % of forecasts. After the inflection it is about a coin flip (46 %, 37 forecasts) (Figure 3). The same pattern holds at 1- and 2-year horizons.
4. **Geographically, the S-curve won the majority of forecasts in only 8 of 49 countries** (Brazil, Colombia, Denmark, Iceland, Japan, Romania, South Africa, Turkey), and exactly half in 9 more (Figure 4).
5. **The data follows the logistic ODE on average, not year by year.** In the 22 markets past their inflection with a free ceiling, median yearly growth in every band of $x = P/K$ lies within 0.07 of the parabola $y = x(1-x)$ the ODE predicts (Figure 5b): growth rises, peaks around $P = K/2$ and falls to zero at $K$, the stable equilibrium. Individual years scatter widely ($R^2 = 0.52$ over 286 yearly changes), because policy shocks push growth up or down in ways the model does not contain.

**Why it fails (the mathematics).** Well before the inflection, $e^{-r(t-t_0)} \gg 1$, so

$$P(t) = \frac{K}{1 + e^{-r(t-t_0)}} \approx K e^{r(t - t_0)} = \left(K e^{-r t_0}\right) e^{rt}.$$

The early curve is an exponential, and the data can only pin down the product $K e^{-r t_0}$, not $K$ and $t_0$ separately. A high ceiling reached late and a low ceiling reached early produce the same early data. Information about $K$ only arrives once the curve starts bending, at $P = K/2$ where $P'' = 0$. A forecast made before then is extrapolating a parameter the data does not contain.

**Caveats.** Stage labels use $t_0$ from the full 2010–2025 data (hindsight). Only 37 three-year forecasts fall after the inflection. In 15 of the 37 "past inflection" markets (e.g. Germany, France, Italy) the fitted $K$ sits at the highest share observed: the curve flattened, but that may be a policy-driven plateau rather than true saturation.

## Figures

| Figure | Shows | Made by |
|--------|-------|---------|
| `figures/fig1_fits.pdf` | Logistic vs exponential fit for 9 markets | `src/analysis_fit.py` |
| `figures/fig2_k_convergence.pdf` | $K$ estimate vs years relative to the inflection | `src/analysis_fit.py` |
| `figures/fig3_forecast_by_stage.pdf` | Forecast error by adoption stage, S-curve vs naive | `src/analysis_forecast.py` |
| `figures/fig4_win_rate_map.pdf` | Share of forecasts the S-curve won, by country | `src/make_map.py` |
| `figures/fig5_ode.pdf` | Slope field (Norway) and phase plot of yearly growth against share | `src/analysis_theory.py` |

## Limitations

The logistic model is a simplification. Its weaknesses are part of what this project seeks to measure.

- **Fixed ceiling.** $K$ is assumed constant. In reality the saturation level moves with policy, prices, charging infrastructure and model availability.
- **Symmetric curve.** The logistic curve rises and flattens symmetrically around $t_0$. Real adoption can accelerate fast and plateau slowly, or the reverse.
- **No external drivers.** Subsidies, tax changes and emissions rules do not appear in the model. When policy shifts, for example Europe's 2020 jump under the EU CO₂ targets or Germany's incentive cuts in 2022–2023, the model mistakes the effect for a change in the curve itself.
- **Identifiability before the inflection.** The early part of an S-curve looks almost exponential, so many combinations of $(K, r, t_0)$ fit it about equally well. The ceiling $K$ cannot be pinned down until the data passes $P = K/2$.
- **Small sample.** Each country has at most 16 annual points to estimate 3 parameters, and most early points are close to zero and carry little information.
- **Measurement.** The data pools battery-electric and plug-in hybrid cars, whose relative shares change over time. It measures the share of new sales, not the share of cars on the road, and the IEA revises figures between releases.
- **Aggregation.** National and world figures combine markets that are at very different stages of adoption.

## Repository structure

```
data/raw/                 source data (frozen copies)
src/fetch_data.py         downloads the data
src/models.py             logistic, exponential and naive models; fitting helpers; AIC
src/style.py              shared figure style
src/analysis_fit.py       analysis 1 -> fig1, fig2, results/fit_parameters.csv, results/k_convergence.csv
src/analysis_forecast.py  analysis 2 -> fig3, results/forecast_*.csv, results/country_win_rate.csv
src/make_map.py           world map -> fig4
src/analysis_theory.py    analysis 3 -> fig5, results/ode_checks.txt, results/phase_bins.csv
src/run_all.py            runs all four scripts in order
results/                  analysis outputs (CSV)
figures/                  exported figures (PDF)
docs/index.html           website (served by GitHub Pages)
docs/img/                 PNG copies of the figures for the website
```

## Reproduce

```bash
pip install -r requirements.txt
python src/fetch_data.py   # optional: refresh the data
python src/run_all.py      # analyses, results/ and figures/
```
