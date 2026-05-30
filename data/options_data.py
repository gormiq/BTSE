from __future__ import annotations

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from config import (  # noqa: E402
    SPOT, RISK_FREE_RATE, DIVIDEND_YIELD, MONEYNESS_GRID, MATURITY_GRID,
    TRUE_PARAMS, SYNTHETIC_PRICE_NOISE, QUAD_POINTS, QUAD_UPPER, OPTIONS_CSV,
)
from model.heston_pricer import make_pricer  # noqa: E402
from model.black_scholes import implied_vol  # noqa: E402

jax.config.update("jax_enable_x64", True)


def try_fetch_spot(ticker_candidates=("^GSPC", "^SPX")):
    """Próbuje pobrać aktualny spot S&P 500 przez yfinance."""
    try:
        import yfinance as yf
    except Exception as e:  # pragma: no cover
        print(f"[data] yfinance niedostępne: {e}")
        return None
    for t in ticker_candidates:
        try:
            hist = yf.Ticker(t).history(period="5d")
            if len(hist) > 0:
                spot = float(hist["Close"].iloc[-1])
                print(f"[data] pobrano spot {t} = {spot:.2f}")
                return spot
        except Exception as e:  # pragma: no cover
            print(f"[data] nie udało się pobrać {t}: {e}")
    return None


def generate_synthetic(spot):
    """
    Generuje syntetyczny łańcuch opcji z modelu Hestona (z dodanym szumem).
    """
    pricer = make_pricer(QUAD_POINTS, QUAD_UPPER)
    rng = np.random.default_rng(123)        # stałe ziarno = powtarzalne dane
    p = TRUE_PARAMS
    rows = []

    # Dla każdej zapadalności i każdego moneyness tworzymy jedną opcję.
    for T in MATURITY_GRID:
        # strike = moneyness * spot (np. moneyness 0.95 -> strike 5% poniżej spotu)
        strikes = np.array([m * spot for m in MONEYNESS_GRID])
        Kj = jnp.asarray(strikes)
        Tj = jnp.full_like(Kj, T)

        # 1) "czysta" cena z modelu Hestona przy prawdziwych parametrach
        prices = np.asarray(pricer(
            spot, Kj, Tj, RISK_FREE_RATE, DIVIDEND_YIELD,
            p["kappa"], p["theta"], p["xi"], p["rho"], p["v0"],
        ))

        # 2) dodajem szum rynkowy (odchylenie standardowe proporcjonalne do spotu)
        noise = rng.normal(0.0, SYNTHETIC_PRICE_NOISE * spot, size=prices.shape)
        noisy = np.maximum(prices + noise, 1e-6)    # cena nie może być ujemna

        # 3) liczymy implied volatility (tylko do wykresów/zapisu)
        ivs = np.asarray(implied_vol(
            jnp.asarray(noisy), spot, Kj, Tj, RISK_FREE_RATE, DIVIDEND_YIELD
        ))

        # 4) zapisuje jeden wiersz na opcję
        for K, mp, iv, m in zip(strikes, noisy, ivs, MONEYNESS_GRID):
            rows.append(dict(strike=float(K), maturity=float(T),
                             market_price=float(mp), market_iv=float(iv),
                             spot=float(spot), r=RISK_FREE_RATE,
                             q=DIVIDEND_YIELD, moneyness=float(m),
                             source="synthetic"))
    return pd.DataFrame(rows)


def build_dataset():
    spot = try_fetch_spot() or SPOT
    # Dla SPX realne łańcuchy przez yfinance są zwykle niedostępne, więc
    # generuje spójny syntetyczny łańcuch przy realnym (lub domyślnym) spocie.
    df = generate_synthetic(spot)
    os.makedirs(os.path.dirname(OPTIONS_CSV), exist_ok=True)
    df.to_csv(OPTIONS_CSV, index=False)
    print(f"[data] zapisano {len(df)} opcji do {OPTIONS_CSV}")
    print(df.head())
    return df


def load_dataset():
    """Wczytuje zapisany łańcuch opcji (buduje go, jeśli nie istnieje)."""
    if not os.path.exists(OPTIONS_CSV):
        return build_dataset()
    return pd.read_csv(OPTIONS_CSV)


if __name__ == "__main__":
    build_dataset()
