"""
Kalibracja gradientowa "backward through diffeqsolve".

Demonstracja kluczowej cechy diffrax: solver SDE jest RÓŻNICZKOWALNY, więc
gradient funkcji straty względem parametrów Hestona można policzyć przez
propagację wsteczną PRZEZ całą symulację Monte Carlo. Dzięki temu kalibracja
to spadek gradientowy (a nie przeszukiwanie siatki).

Dla czytelności demonstrujemy na płaszczyźnie (ξ, ρ): pozostałe parametry
(κ, θ, v₀) ustalamy na wartościach prawdziwych, startujemy z punktu w obszarze
wysokiej straty i schodzimy gradientowo do "doliny". Zwracamy trajektorię
(ξ, ρ) do nałożenia na mapę straty.

Common Random Numbers: używamy STAŁEGO klucza losowego, więc strata jest
deterministyczną, gładką funkcją parametrów (warunek sensownego gradientu).
"""
from __future__ import annotations

import os
import sys

import diffrax
import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import RISK_FREE_RATE, DIVIDEND_YIELD, TRUE_PARAMS  # noqa: E402

jax.config.update("jax_enable_x64", True)


def _simulate_terminal(key, S0, r, q, kappa, theta, xi, rho, v0,
                       T, n_steps, n_paths):
    """Symuluje S_T (tylko wartość końcowa) — różniczkowalnie przez diffrax."""
    dt0 = T / n_steps

    def drift(t, y, args):
        v_pos = jnp.maximum(y[1], 0.0)
        return jnp.array([(r - q) - 0.5 * v_pos, kappa * (theta - v_pos)])

    def diffusion(t, y, args):
        # Podłoga 1e-8 pod pierwiastkiem: różniczkowanie sqrt(v) w v=0 dałoby
        # nieskończony (NaN) gradient. Floor utrzymuje pochodną skończoną.
        sv = jnp.sqrt(jnp.maximum(y[1], 1e-8))
        rho_c = jnp.sqrt(jnp.maximum(1.0 - rho**2, 1e-8))
        return jnp.array([[sv, 0.0],
                          [xi * sv * rho, xi * sv * rho_c]])

    def run_one(k):
        bm = diffrax.VirtualBrownianTree(0.0, T, tol=dt0, shape=(2,),
                                         key=k)
        terms = diffrax.MultiTerm(diffrax.ODETerm(drift),
                                  diffrax.ControlTerm(diffusion, bm))
        sol = diffrax.diffeqsolve(
            terms, diffrax.Euler(), 0.0, T, dt0,
            jnp.array([jnp.log(S0), v0]),
            saveat=diffrax.SaveAt(t1=True), max_steps=n_steps + 10)
        return jnp.exp(sol.ys[-1, 0])

    keys = jax.random.split(key, n_paths)
    return jax.vmap(run_one)(keys)


def make_mc_loss(df, fixed, key, n_steps=40, n_paths=3000):
    """Buduje deterministyczną funkcję straty MC(ξ, ρ) (CRN: stały klucz)."""
    S = float(df["spot"].iloc[0])
    kappa, theta, v0 = fixed["kappa"], fixed["theta"], fixed["v0"]
    # grupy per zapadalność (stałe domknięcia)
    groups = []
    for Tm, sub in df.groupby("maturity"):
        Ks = jnp.asarray(sub["strike"].to_numpy(float))
        mkt = jnp.asarray((sub["market_price"] / S).to_numpy(float))
        groups.append((float(Tm), Ks, mkt))

    def mc_loss(params):
        xi, rho = params[0], params[1]
        total, count = 0.0, 0
        for Tm, Ks, mkt in groups:
            ST = _simulate_terminal(key, S, RISK_FREE_RATE, DIVIDEND_YIELD,
                                    kappa, theta, xi, rho, v0,
                                    Tm, n_steps, n_paths)
            payoff = jnp.maximum(ST[:, None] - Ks[None, :], 0.0)
            model = jnp.exp(-RISK_FREE_RATE * Tm) * payoff.mean(axis=0) / S
            total = total + jnp.sum((model - mkt) ** 2)
            count += Ks.shape[0]
        return total / count

    return mc_loss


def calibrate(df, fixed=None, start=(0.90, -0.35), n_iter=60, lr=0.03,
              seed=0, maturity=None):
    """
    Adam na (ξ, ρ) z gradientem przez symulację. Zwraca (trajektoria, loss).

    Dla lekkości i czytelności kalibrujemy do JEDNEJ zapadalności (domyślnie
    najdłuższej) — wystarcza, by powstała wyraźna "dolina" ξ–ρ, a graf
    odwrotnego różniczkowania pozostaje mały.
    """
    fixed = fixed or {k: TRUE_PARAMS[k] for k in ["kappa", "theta", "v0"]}
    if maturity is None:
        maturity = float(df["maturity"].max())
    df = df[np.isclose(df["maturity"], maturity)].copy()
    print(f"[calib] kalibracja do zapadalności T={maturity:.2f} "
          f"({len(df)} opcji)", flush=True)

    key = jax.random.PRNGKey(seed)
    mc_loss = make_mc_loss(df, fixed, key)
    # val_grad zwraca jednocześnie wartość straty i jej gradient po (ξ, ρ).
    # Gradient liczony jest PRZEZ symulację diffrax (backward through diffeqsolve).
    val_grad = jax.jit(jax.value_and_grad(mc_loss))

    # Optymalizator Adam (zaimplementowany ręcznie dla przejrzystości):
    #   p   = bieżący punkt (ξ, ρ)
    #   m   = wygładzony gradient (1. moment)
    #   v   = wygładzony kwadrat gradientu (2. moment)
    #   b1, b2, eps = standardowe stałe Adama
    #   lo, hi      = granice, do których przycinamy parametry
    p = jnp.array(start, dtype=float)
    m = jnp.zeros(2)
    v = jnp.zeros(2)
    b1, b2, eps = 0.9, 0.999, 1e-8
    lo = jnp.array([0.05, -0.97])
    hi = jnp.array([1.20, 0.30])

    traj, losses = [np.asarray(p)], []
    print("[calib] kompilacja gradientu przez solver (1. iteracja)...",
          flush=True)
    for t in range(1, n_iter + 1):
        loss, g = val_grad(p)                    # strata i gradient
        # Aktualizacja Adama: wygładzamy gradient i jego kwadrat, korygujemy
        # obciążenie (bias correction), robimy krok i przycinamy do [lo, hi].
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g ** 2
        mhat = m / (1 - b1 ** t)
        vhat = v / (1 - b2 ** t)
        p = p - lr * mhat / (jnp.sqrt(vhat) + eps)
        p = jnp.clip(p, lo, hi)
        traj.append(np.asarray(p))
        losses.append(float(loss))
        if t % 5 == 0 or t == 1:
            print(f"  iter {t:3d}  loss={float(loss):.3e}  "
                  f"ξ={float(p[0]):.3f}  ρ={float(p[1]):.3f}", flush=True)
    return np.array(traj), np.array(losses)


if __name__ == "__main__":
    from data.get_data import load_dataset

    df = load_dataset()
    print("[calib] gradient descent backward through diffeqsolve...")
    traj, losses = calibrate(df)
    print(f"[calib] start ξ,ρ = {traj[0]}  ->  optimum ξ,ρ = {traj[-1]}")
    print(f"[calib] true  ξ,ρ = ({TRUE_PARAMS['xi']}, {TRUE_PARAMS['rho']})")
