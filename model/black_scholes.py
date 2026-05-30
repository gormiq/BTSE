"""
Black-Scholes: ceny opcji, vega oraz odwracanie ceny na implied volatility.

Po co to w projekcie Hestona?
  - implied volatility (IV) to cena opcji wyrażona "w jednostkach zmienności";
    używamy jej WYŁĄCZNIE do wykresów (powierzchnia IV, posterior predictive),
    a nie do samej kalibracji (ta działa w cenach).
  - financepy_call_price to niezależna wycena BS (do walidacji).

Wszystko w JAX, żeby było szybkie i wektoryzowane (liczymy wiele opcji naraz).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.scipy.stats import norm

jax.config.update("jax_enable_x64", True)


def bs_call_price(S, K, T, r, q, sigma):
    """
    Cena europejskiej opcji call ze wzoru Blacka-Scholesa.

    S, K, T : spot, strike, czas do wygaśnięcia
    r, q    : stopa wolna od ryzyka, stopa dywidendy
    sigma   : zmienność
    """
    sigma = jnp.maximum(sigma, 1e-8)            # ochrona przed dzieleniem przez 0
    sqrtT = jnp.sqrt(jnp.maximum(T, 1e-12))

    # Standardowe d1, d2 z wzoru Blacka-Scholesa.
    d1 = (jnp.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * sqrtT)
    d2 = d1 - sigma * sqrtT

    # norm.cdf to dystrybuanta rozkładu normalnego N(.).
    return S * jnp.exp(-q * T) * norm.cdf(d1) - K * jnp.exp(-r * T) * norm.cdf(d2)


def bs_vega(S, K, T, r, q, sigma):
    """
    Vega = pochodna ceny opcji po zmienności (jak mocno cena reaguje na sigma).
    Tu już nieużywana w inwersji (przeszliśmy na bisekcję), ale przydatna sama
    w sobie i zostawiona dla kompletności.
    """
    sigma = jnp.maximum(sigma, 1e-8)
    sqrtT = jnp.sqrt(jnp.maximum(T, 1e-12))
    d1 = (jnp.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * sqrtT)
    return S * jnp.exp(-q * T) * norm.pdf(d1) * sqrtT


def implied_vol(price, S, K, T, r, q, n_iter: int = 80):
    """
    Odwraca cenę opcji na implied volatility metodą BISEKCJI.

    Pomysł bisekcji: cena Blacka-Scholesa ROŚNIE wraz ze zmiennością. Szukamy
    więc takiej sigmy, dla której cena BS = cena zadana, połowiąc przedział:
      1. zaczynamy od przedziału [lo, hi] = [bardzo mała vol, bardzo duża vol],
      2. liczymy cenę w środku (mid),
      3. jeśli cena w środku jest za wysoka -> szukana sigma jest niżej (hi = mid),
         w przeciwnym razie wyżej (lo = mid),
      4. powtarzamy; przedział kurczy się dwukrotnie za każdym krokiem.

    Bisekcja jest BARDZO odporna (zawsze zbieżna), w odróżnieniu od metody
    Newtona, która "wybucha", gdy vega ~ 0 (głęboko ITM/OTM). IV liczymy tylko
    do wykresów, więc liczy się odporność, nie gradient.
    """
    # Najpierw przycinamy cenę do dopuszczalnego przedziału:
    #   - nie mniej niż wartość wewnętrzna (inaczej nie ma rozwiązania),
    #   - nie więcej niż zdyskontowany spot (górna granica ceny call).
    discounted_spot = S * jnp.exp(-q * T)
    intrinsic_value = jnp.maximum(discounted_spot - K * jnp.exp(-r * T), 0.0)
    price = jnp.clip(price, intrinsic_value + 1e-12, discounted_spot - 1e-12)

    # Początkowy przedział poszukiwań zmienności [0.0001, 5.0].
    # (mnożenie przez 1.0 wymusza kształt po broadcastingu z K, T)
    lo = jnp.full_like(price * 1.0, 1e-4)
    hi = jnp.full_like(price * 1.0, 5.0)

    def one_bisection_step(_, bounds):
        lo, hi = bounds
        mid = 0.5 * (lo + hi)
        price_at_mid = bs_call_price(S, K, T, r, q, mid)

        price_too_high = price_at_mid > price
        # Jeśli za wysoko -> zmniejsz górną granicę; inaczej -> podnieś dolną.
        hi = jnp.where(price_too_high, mid, hi)
        lo = jnp.where(price_too_high, lo, mid)
        return (lo, hi)

    # Powtarzamy bisekcję n_iter razy (fori_loop = pętla zoptymalizowana w JAX).
    lo, hi = jax.lax.fori_loop(0, n_iter, one_bisection_step, (lo, hi))

    # Wynik = środek ostatecznego (bardzo wąskiego) przedziału.
    return 0.5 * (lo + hi)


def financepy_call_price(S, K, T, r, q, sigma):
    """
    Niezależna wycena Black-Scholes przez bibliotekę financepy (do walidacji).
    Jeśli financepy jest niedostępne, rzuca ImportError.
    """
    from financepy.utils.global_types import OptionTypes
    from financepy.models.black_scholes_analytic import bs_value

    return bs_value(S, T, K, r, q, sigma, OptionTypes.EUROPEAN_CALL.value)


if __name__ == "__main__":
    # Test własny: jeśli wycenimy opcję przy znanej sigmie, a potem odwrócimy
    # cenę z powrotem na IV, powinniśmy odzyskać tę samą sigmę.
    S, K, T, r, q, true_sigma = 100.0, 100.0, 1.0, 0.03, 0.0, 0.25
    price = bs_call_price(S, K, T, r, q, true_sigma)
    recovered = implied_vol(price, S, jnp.array(K), jnp.array(T), r, q)
    print(f"cena={float(price):.4f}  odzyskane_iv={float(recovered):.4f}")
    assert abs(float(recovered) - true_sigma) < 1e-4
    print("OK: inwersja implied vol odzyskuje zmienność.")
