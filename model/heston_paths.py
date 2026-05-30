"""
Symulacja ścieżek modelu Hestona przez diffrax (różniczkowalny solver równań).

Ten moduł służy WYŁĄCZNIE do wizualizacji (wykres "Monte Carlo paths"). Sama
kalibracja używa wyceny przez funkcję charakterystyczną (model/heston_pricer.py).

Model Hestona (pod miarą ryzykowno-neutralną):
    dS = (r - q) S dt + sqrt(v) S dW1        # cena
    dv = kappa (theta - v) dt + xi sqrt(v) dW2   # wariancja
    korelacja(dW1, dW2) = rho

Dwie sztuczki, które stosujemy:
  1. Zamiast ceny S symulujemy log-cenę X = ln(S) — jest stabilniejsza, a cenę
     odtwarzamy na końcu jako S = exp(X). Równanie na X:
         dX = (r - q - 0.5 v) dt + sqrt(v) dW1
  2. Skorelowane ruchy Browna budujemy z DWÓCH niezależnych (Z1, Z2):
         dW1 = dZ1
         dW2 = rho dZ1 + sqrt(1 - rho^2) dZ2
     (to standardowy sposób uzyskania korelacji rho).

Schemat: Euler z "full truncation" — w miejscach z sqrt(v) i w dryfie wariancji
używamy max(v, 0), bo wariancja w dyskretyzacji może chwilowo zejść poniżej zera.
"""
from __future__ import annotations

import diffrax
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


def simulate_paths(key, S0, r, q, kappa, theta, xi, rho, v0,
                   horizon, n_steps, n_paths):
    """
    Symuluje n_paths ścieżek modelu Hestona.

    Zwraca trzy tablice:
      times   : (n_steps + 1,)               — siatka czasowa
      S_paths : (n_paths, n_steps + 1)        — ścieżki ceny
      v_paths : (n_paths, n_steps + 1)        — ścieżki wariancji
    """
    t0, t1 = 0.0, horizon
    dt = horizon / n_steps                       # krok czasowy
    times = jnp.linspace(t0, t1, n_steps + 1)
    saveat = diffrax.SaveAt(ts=times)            # w których chwilach zapisać wynik

    # --- Część deterministyczna równania (dryf) ---------------------------
    # Stan y = [X, v] = [log-cena, wariancja].
    def drift(t, y, args):
        log_price, variance = y
        v_pos = jnp.maximum(variance, 0.0)       # full truncation
        d_logprice = (r - q) - 0.5 * v_pos
        d_variance = kappa * (theta - v_pos)
        return jnp.array([d_logprice, d_variance])

    # --- Część losowa równania (dyfuzja) ----------------------------------
    # Zwraca macierz 2x2, która mnoży wektor dwóch niezależnych ruchów Browna
    # (dZ1, dZ2) i daje przyrosty stanu (dX, dv).
    def diffusion(t, y, args):
        log_price, variance = y
        sqrt_v = jnp.sqrt(jnp.maximum(variance, 0.0))
        # wiersz 1 (dX): sqrt(v) * dZ1
        # wiersz 2 (dv): xi*sqrt(v)*(rho dZ1 + sqrt(1-rho^2) dZ2)
        return jnp.array([
            [sqrt_v,                 0.0],
            [xi * sqrt_v * rho,      xi * sqrt_v * jnp.sqrt(1.0 - rho**2)],
        ])

    # --- Symulacja JEDNEJ ścieżki -----------------------------------------
    def simulate_one_path(path_key):
        # Źródło losowości: dwuwymiarowy ruch Browna.
        brownian = diffrax.VirtualBrownianTree(
            t0, t1, tol=dt / 10.0, shape=(2,), key=path_key)

        # Równanie = część deterministyczna (ODETerm) + losowa (ControlTerm).
        terms = diffrax.MultiTerm(
            diffrax.ODETerm(drift),
            diffrax.ControlTerm(diffusion, brownian),
        )

        y0 = jnp.array([jnp.log(S0), v0])        # stan początkowy [ln S0, v0]
        solution = diffrax.diffeqsolve(
            terms, diffrax.Euler(), t0, t1, dt, y0,
            saveat=saveat, max_steps=n_steps + 10)

        log_price_path = solution.ys[:, 0]
        variance_path = solution.ys[:, 1]
        return jnp.exp(log_price_path), jnp.maximum(variance_path, 0.0)

    # --- Symulacja WIELU ścieżek naraz (jax.vmap = wektoryzacja) ----------
    path_keys = jax.random.split(key, n_paths)   # osobny klucz losowy na ścieżkę
    S_paths, v_paths = jax.vmap(simulate_one_path)(path_keys)
    return times, S_paths, v_paths


if __name__ == "__main__":
    import numpy as np
    from config import (SPOT, RISK_FREE_RATE, DIVIDEND_YIELD, TRUE_PARAMS,
                        PATH_HORIZON, PATH_STEPS)

    key = jax.random.PRNGKey(0)
    t, S, v = simulate_paths(
        key, SPOT, RISK_FREE_RATE, DIVIDEND_YIELD,
        TRUE_PARAMS["kappa"], TRUE_PARAMS["theta"], TRUE_PARAMS["xi"],
        TRUE_PARAMS["rho"], TRUE_PARAMS["v0"],
        PATH_HORIZON, PATH_STEPS, 8)

    print("kształt S:", S.shape, "kształt v:", v.shape)
    print("S_T (8 ścieżek):", np.asarray(S[:, -1]))
    print("średnia v_T:", float(np.mean(v[:, -1])))
    assert np.all(np.asarray(v) >= 0), "wariancja musi być nieujemna"
    print("OK: ścieżki zasymulowane, wariancja nieujemna.")
