"""
Próbkowanie posterioru parametrów Hestona metodą NUTS (numpyro).

Wynik konwertowany jest do arviz.InferenceData (posterior, sample_stats,
posterior_predictive, observed_data) i zapisywany do NetCDF, aby moduły
wizualizacji mogły z niego korzystać bez ponownego próbkowania.
"""
from __future__ import annotations

import os
import sys

import jax
import jax.numpy as jnp
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import arviz as az  # noqa: E402
import numpyro  # noqa: E402
from numpyro.infer import MCMC, NUTS, Predictive  # noqa: E402

from config import (  # noqa: E402
    QUAD_POINTS, QUAD_UPPER, MCMC_WARMUP, MCMC_SAMPLES, MCMC_CHAINS,
    MCMC_SEED, MCMC_TARGET_ACCEPT, IDATA_NETCDF,
)
from model.heston_pricer import gauss_legendre_nodes  # noqa: E402
from model.likelihood import heston_model, PARAM_NAMES  # noqa: E402

jax.config.update("jax_enable_x64", True)


def run_mcmc(df: pd.DataFrame, warmup=MCMC_WARMUP, samples=MCMC_SAMPLES,
             chains=MCMC_CHAINS, seed=MCMC_SEED, save=True):
    """Uruchamia NUTS i zwraca arviz.InferenceData."""
    numpyro.set_host_device_count(chains)

    # --- Przygotowanie danych dla modelu ----------------------------------
    # Spot, stopy i wektory (strike, zapadalność). Ceny normalizujemy przez
    # spot (cena/spot), bo w tej skali pracuje likelihood.
    S = float(df["spot"].iloc[0])
    r = float(df["r"].iloc[0])
    q = float(df["q"].iloc[0])
    K = jnp.asarray(df["strike"].to_numpy(dtype=float))
    T = jnp.asarray(df["maturity"].to_numpy(dtype=float))
    price_obs = jnp.asarray((df["market_price"] / S).to_numpy(dtype=float))

    # Punkty/wagi kwadratury (raz, używane przy każdej wycenie w samplerze).
    nodes, weights = gauss_legendre_nodes(QUAD_POINTS, QUAD_UPPER)

    # --- Konfiguracja samplera NUTS ---------------------------------------
    kernel = NUTS(heston_model, target_accept_prob=MCMC_TARGET_ACCEPT)
    # chain_method="sequential": uruchamiamy łańcuchy kolejno na jednym
    # urządzeniu CPU. Unika to wymogu wielu urządzeń JAX (chain_method
    # "parallel"), a wciąż daje poprawne R-hat z wielu łańcuchów.
    mcmc = MCMC(kernel, num_warmup=warmup, num_samples=samples,
                num_chains=chains, chain_method="sequential",
                progress_bar=True)

    # --- Właściwe próbkowanie posterioru ----------------------------------
    rng = jax.random.PRNGKey(seed)
    mcmc.run(rng, S, K, T, r, q, nodes, weights, price_obs=price_obs)
    mcmc.print_summary()                     # wypisuje R-hat, ESS itd.

    # --- Posterior predictive ---------------------------------------------
    # Dla każdej próbki parametrów generujemy przewidywane ceny "obs" na tej
    # samej siatce opcji — użyjemy ich w teście posterior predictive (PPC).
    posterior = mcmc.get_samples()
    pred = Predictive(heston_model, posterior_samples=posterior)
    ppc = pred(jax.random.PRNGKey(seed + 1), S, K, T, r, q, nodes, weights,
               price_obs=None)

    # --- Pakowanie wyników do formatu arviz (do diagnostyki i wykresów) ---
    idata = az.from_numpyro(
        mcmc,
        posterior_predictive={"obs": ppc["obs"]},
    )

    if save:
        idata.to_netcdf(IDATA_NETCDF)
        print(f"[mcmc] zapisano posterior do {IDATA_NETCDF}")
    return idata


def load_idata():
    """Wczytuje zapisany InferenceData."""
    if not os.path.exists(IDATA_NETCDF):
        raise FileNotFoundError(
            f"Brak {IDATA_NETCDF}. Uruchom najpierw run_mcmc / main.py."
        )
    return az.from_netcdf(IDATA_NETCDF)


if __name__ == "__main__":
    from data.get_data import load_dataset

    df = load_dataset()
    # mniejszy przebieg do szybkiego testu modułu
    run_mcmc(df, warmup=150, samples=300, chains=1)
