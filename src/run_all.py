"""Run the full pipeline in order: analysis 1, analysis 2, world map, analysis 3.

Usage (from the repo root):  python src/run_all.py
(Data is already in data/raw/; run src/fetch_data.py first only to refresh it.)
"""
import analysis_fit
import analysis_forecast
import analysis_theory
import make_map

if __name__ == "__main__":
    print("== Analysis 1: hindsight fits ==")
    analysis_fit.main()
    print("\n== Analysis 2: forecast test ==")
    analysis_forecast.main()
    print("\n== Figure 4: map ==")
    make_map.main()
    print("\n== Analysis 3: the ODE behind the curve ==")
    analysis_theory.main()
