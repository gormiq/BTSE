"""
Bayesowski model kalibracji Hestona w numpyro.

Parametryzacja i priory
-----------------------
Pięć parametrów Hestona (κ, θ, ξ, ρ, v₀). Priory dobrane słabo-informacyjnie,
odzwierciedlające typowe wartości rynkowe dla indeksów akcyjnych:

  κ  ~ LogNormal       (dodatnie, tempo powrotu do średniej)
  θ  ~ LogNormal       (dodatnia wariancja długoterminowa)
  ξ  ~ LogNormal       (dodatni vol-of-vol)
  ρ  ~ Uniform(-0.95, 0.5)   (ujemny skew typowy dla akcji)
  v₀ ~ LogNormal       (dodatnia wariancja początkowa)

Likelihood
----------
Obserwujemy znormalizowane ceny rynkowe call (cena / spot). Zakładamy szum
Gaussowski wokół ceny modelowej Hestona:

    p_obs ~ Normal(p_model(θ_Heston), σ)
    σ     ~ HalfNormal

Pracujemy w cenach (a nie w implied vol) w samym likelihood, bo wycena przez
funkcję charakterystyczną jest gładka i tania w gradiencie, podczas gdy
inwersja do IV w środku NUTS bywa numerycznie niestabilna. Implied vol liczymy
osobno do wizualizacji.
"""
from __future__ import annotations

import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist


PARAM_NAMES = ["kappa", "theta", "xi", "rho", "v0"]


def heston_model(S, K, T, r, q, nodes, weights, price_obs=None):
    """
    Model numpyro. `price_obs` to znormalizowane ceny (cena/spot) lub None
    (do prior/posterior predictive).
    """
    # --- Priory (rozkłady a priori parametrów) ----------------------------
    # LogNormal dla parametrów, które muszą być dodatnie. Pierwszy argument to
    # logarytm "typowej" wartości (mediany), drugi to rozrzut.
    kappa = numpyro.sample("kappa", dist.LogNormal(jnp.log(2.0), 0.6))
    theta = numpyro.sample("theta", dist.LogNormal(jnp.log(0.04), 0.6))
    xi = numpyro.sample("xi", dist.LogNormal(jnp.log(0.5), 0.6))
    # rho musi być w (-1, 1); zawężamy do (-0.95, 0.5) — typowy ujemny skew akcji.
    rho = numpyro.sample("rho", dist.Uniform(-0.95, 0.5))
    v0 = numpyro.sample("v0", dist.LogNormal(jnp.log(0.04), 0.6))
    # sigma = poziom szumu w likelihood (też estymowany przez model).
    sigma = numpyro.sample("sigma", dist.HalfNormal(0.01))

    # --- Cena modelowa ----------------------------------------------------
    # Wyceniamy opcje modelem Hestona (funkcja charakterystyczna) i normalizujemy
    # przez spot, żeby porównywać w tej samej skali co dane.
    from model.heston_pricer import heston_call_price
    call = heston_call_price(S, K, T, r, q, kappa, theta, xi, rho, v0,
                             nodes, weights)
    p_model = call / S
    numpyro.deterministic("p_model", p_model)   # zapamiętujemy do diagnostyki

    # --- Likelihood -------------------------------------------------------
    # Obserwowana (znormalizowana) cena = cena modelu + szum gaussowski o sd sigma.
    # Gdy price_obs=None, numpyro próbkuje "obs" (tryb posterior predictive).
    numpyro.sample("obs", dist.Normal(p_model, sigma), obs=price_obs)


def prior_dict_to_arrays(samples):
    """Pomocnik: wyciąga (N, 5) macierz parametrów z dict próbek numpyro."""
    return jnp.stack([samples[p] for p in PARAM_NAMES], axis=-1)
