"""
Główny skrypt: Bayesowska kalibracja modelu Hestona do cen opcji SPX.

Pipeline:
  1. Dane       -> data/get_data.py  (yfinance lub syntetyczne z Hestona)
  2. Inferencja -> inference/run_mcmc.py (NUTS, numpyro) -> posterior.nc
  3. Wizualizacja -> 5 wykresów do output/

Użycie:
  python main.py                      # pełny przebieg
  python main.py --quick              # szybki przebieg (mały MCMC) do testów
  python main.py --skip-mcmc          # użyj zapisanego posterioru, tylko wykresy
  python main.py --extra-plots        # dodatkowo: mapa straty + kalibracja diffrax
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (MCMC_WARMUP, MCMC_SAMPLES, MCMC_CHAINS, IDATA_NETCDF,
                    TRUE_PARAMS, OUTPUT_DIR)


def main():
    parser = argparse.ArgumentParser(description="Bayesowska kalibracja Hestona")
    parser.add_argument("--quick", action="store_true",
                        help="szybki, mały przebieg MCMC (test)")
    parser.add_argument("--skip-mcmc", action="store_true",
                        help="pomiń MCMC, użyj zapisanego posterioru")
    parser.add_argument("--extra-plots", action="store_true",
                        help="dodatkowe wykresy: mapa straty ξ–ρ + kalibracja "
                             "gradientowa przez diffrax (wolne, ~2 min)")
    args = parser.parse_args()

    from data.get_data import load_dataset
    from inference.run_mcmc import run_mcmc, load_idata
    from visualization.plot_paths import plot_paths
    from visualization.plot_iv_surface import plot_iv_surface
    from visualization.plot_corner import plot_corner
    from visualization.plot_trace import plot_trace
    from visualization.plot_ppc import plot_ppc

    print("=" * 70)
    print(" KROK 1/3: Dane opcyjne")
    print("=" * 70)
    df = load_dataset()
    print(f"Wczytano {len(df)} opcji, spot = {df['spot'].iloc[0]:.2f}, "
          f"źródło = {df['source'].iloc[0]}")

    print("\n" + "=" * 70)
    print(" KROK 2/3: Wnioskowanie MCMC (NUTS)")
    print("=" * 70)
    if args.skip_mcmc and os.path.exists(IDATA_NETCDF):
        print("Pomijam MCMC — wczytuję zapisany posterior.")
        idata = load_idata()
    else:
        if args.quick:
            idata = run_mcmc(df, warmup=150, samples=300, chains=1)
        else:
            idata = run_mcmc(df, warmup=MCMC_WARMUP, samples=MCMC_SAMPLES,
                             chains=MCMC_CHAINS)

    print("\n" + "=" * 70)
    print(" KROK 3/3: Wizualizacje -> output/")
    print("=" * 70)

    # Średnia posterioru jako reprezentatywne parametry dla wykresu ścieżek.
    post = idata.posterior
    mean_params = {k: float(post[k].values.mean())
                   for k in ["kappa", "theta", "xi", "rho", "v0"]}
    print("Parametry (średnia posterioru):")
    for k in ["kappa", "theta", "xi", "rho", "v0"]:
        print(f"  {k:6s} = {mean_params[k]:+.4f}   (prawdziwe: "
              f"{TRUE_PARAMS[k]:+.4f})")

    plot_paths(params=mean_params)
    plot_iv_surface(idata, df)
    plot_corner(idata)
    plot_trace(idata)
    plot_ppc(idata, df)

    if args.extra_plots:
        _extra_plots(idata, df)

    print("\n" + "=" * 70)
    print(" GOTOWE. Wyniki w katalogu output/:")
    print("   - paths.html            (ścieżki Monte Carlo)")
    print("   - iv_surface_fog.html   (powierzchnia IV: mgła niepewności)")
    print("   - corner.html           (corner plot posterioru)")
    print("   - trace.png             (diagnostyka MCMC)")
    print("   - mcmc_summary.csv      (R-hat, ESS)")
    print("   - ppc.html / ppc_scatter.html  (posterior predictive)")
    if args.extra_plots:
        print("   - loss_landscape.html/png       (mapa straty ξ–ρ + posterior)")
        print("   - diffrax_calibration.html/png  (backward through diffeqsolve)")
    print("=" * 70)


def _extra_plots(idata, df):
    """Dodatkowe wizualizacje (--extra-plots): mapa straty + kalibracja diffrax."""
    import numpy as np
    from visualization.plot_loss_landscape import (
        plot_landscape_with_posterior, plot_landscape_with_trajectory)
    from inference.calibrate_diffrax import calibrate

    print("\n" + "=" * 70)
    print(" DODATKOWE WYKRESY (--extra-plots)")
    print("=" * 70)

    # Wariant 1: mapa straty ξ–ρ z nałożoną chmurą posterioru.
    fig1 = plot_landscape_with_posterior(idata, df)
    fig1.write_image(os.path.join(OUTPUT_DIR, "loss_landscape.png"),
                     width=940, height=820, scale=2)

    # Wariant 2: kalibracja gradientowa "backward through diffeqsolve".
    print("Kalibracja gradientowa przez diffrax (wolne — kompilacja ~2 min)...")
    traj, _ = calibrate(df, n_iter=200, lr=0.05)
    np.save(os.path.join(OUTPUT_DIR, "diffrax_traj.npy"), traj)
    Tmax = float(df["maturity"].max())
    df_T = df[np.isclose(df["maturity"], Tmax)].copy()
    fig2 = plot_landscape_with_trajectory(df_T, traj)
    fig2.write_image(os.path.join(OUTPUT_DIR, "diffrax_calibration.png"),
                     width=940, height=820, scale=2)


if __name__ == "__main__":
    main()
