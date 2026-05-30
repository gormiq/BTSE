"""
Wycena europejskich opcji w modelu Hestona przez funkcję charakterystyczną.

================================ IDEA W SKRÓCIE ================================
Modelu Hestona nie da się wycenić tak prosto jak Blacka-Scholesa (brak wzoru na
gęstość ceny). Ale ZNAMY jego funkcję charakterystyczną (transformatę Fouriera
rozkładu log-ceny). Mając ją, cenę opcji call liczymy ze wzoru:

    C = S * e^{-qT} * P1  -  K * e^{-rT} * P2

gdzie P1, P2 to dwa "prawdopodobieństwa" wyrażone całkami Fouriera. Całki liczymy
numerycznie metodą kwadratury Gaussa-Legendre'a (suma ważona w kilku punktach).

Dlaczego tak, a nie symulacją Monte Carlo? Bo sampler NUTS (w kalibracji) wymaga
GŁADKICH gradientów. Ta wycena jest napisana w czystym JAX, więc jest
różniczkowalna i szybka. (Symulację SDE przez diffrax robimy osobno, tylko do
rysowania ścieżek — patrz model/heston_paths.py.)

Używamy sformułowania "Little Heston Trap" (Albrecher i in., 2007) — to wersja
wzoru numerycznie stabilna dla długich zapadalności.
===============================================================================
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from numpy.polynomial.legendre import leggauss

# Wszystkie obliczenia w podwójnej precyzji (potrzebne dla liczb zespolonych).
jax.config.update("jax_enable_x64", True)


def gauss_legendre_nodes(n: int, upper: float):
    """
    Przygotowuje punkty i wagi do numerycznego całkowania na przedziale
    [0, upper] metodą Gaussa-Legendre'a.

    Kwadratura Gaussa-Legendre'a przybliża całkę jako sumę ważoną:
        ∫ f(x) dx  ≈  Σ  waga_k * f(punkt_k)

    Funkcja leggauss zwraca punkty/wagi dla standardowego przedziału [-1, 1],
    więc przeskalowujemy je liniowo na nasz przedział [0, upper].
    """
    x_std, w_std = leggauss(n)              # punkty i wagi na [-1, 1]
    a, b = 0.0, upper                       # docelowy przedział całkowania
    nodes = 0.5 * (b - a) * x_std + 0.5 * (b + a)
    weights = 0.5 * (b - a) * w_std
    return jnp.asarray(nodes), jnp.asarray(weights)


def _heston_integrand(phi, j, S, K, T, r, q, kappa, theta, xi, rho, v0):
    """
    Funkcja podcałkowa dla prawdopodobieństwa P_j (j = 1 lub 2).

    To jest "mięso" modelu Hestona. Liczymy wartość funkcji charakterystycznej
    f_j(phi) i wstawiamy ją do wyrażenia podcałkowego. Wszystkie zmienne mogą
    być wektorami — phi ma kształt punktów kwadratury, a (K, T) kształt opcji,
    i łączą się przez broadcasting.

    Krok po kroku odtwarzamy wzór "Little Heston Trap".
    """
    i = 1j  # jednostka urojona

    # Parametry pomocnicze różne dla P1 i P2 (j = 1 albo 2).
    u = jnp.where(j == 1, 0.5, -0.5)
    b = jnp.where(j == 1, kappa - rho * xi, kappa)
    a = kappa * theta

    # Powtarzające się wyrażenie b - rho*xi*i*phi nazywamy 'm' dla czytelności.
    m = b - rho * xi * i * phi

    # 'd' to pierwiastek dyskryminanty (zespolony).
    d = jnp.sqrt(m**2 - xi**2 * (2.0 * u * i * phi - phi**2))

    # 'g' to współczynnik z formuły Little Trap (używamy wariantu (m - d)/(m + d),
    # który jest stabilny numerycznie dla dużych T).
    g = (m - d) / (m + d)

    # Pomocniczo: e^{-d*T}.
    exp_dT = jnp.exp(-d * T)

    # Współczynniki C i D funkcji charakterystycznej Hestona.
    C = (r - q) * i * phi * T \
        + (a / xi**2) * ((m - d) * T - 2.0 * jnp.log((1.0 - g * exp_dT)
                                                     / (1.0 - g)))
    D = ((m - d) / xi**2) * ((1.0 - exp_dT) / (1.0 - g * exp_dT))

    # Funkcja charakterystyczna: f_j(phi) = exp(C + D*v0 + i*phi*ln S).
    char_func = jnp.exp(C + D * v0 + i * phi * jnp.log(S))

    # Wyrażenie podcałkowe (bierzemy część rzeczywistą).
    integrand = jnp.real(jnp.exp(-i * phi * jnp.log(K)) * char_func / (i * phi))
    return integrand


def _probability_j(j, S, K, T, r, q, kappa, theta, xi, rho, v0,
                   nodes, weights):
    """
    Liczy prawdopodobieństwo P_j = 1/2 + (1/pi) * całka(funkcja podcałkowa).

    Całkę liczymy jako sumę ważoną wartości funkcji podcałkowej w punktach
    kwadratury (nodes) z wagami (weights).
    """
    # Dodajemy wymiary, by zrobić broadcasting:
    #   phi:        (1, liczba_punktów_kwadratury)
    #   K, T:       (liczba_opcji, 1)
    #   integrand:  (liczba_opcji, liczba_punktów_kwadratury)
    phi = nodes[None, :]
    K_col = K[:, None]
    T_col = T[:, None]

    integrand = _heston_integrand(phi, j, S, K_col, T_col, r, q,
                                  kappa, theta, xi, rho, v0)

    # Suma ważona po punktach kwadratury = przybliżenie całki dla każdej opcji.
    integral = jnp.sum(integrand * weights[None, :], axis=1)
    return 0.5 + integral / jnp.pi


def heston_call_price(S, K, T, r, q, kappa, theta, xi, rho, v0,
                      nodes, weights):
    """
    Cena europejskiej opcji CALL w modelu Hestona.

    Argumenty
    ---------
    S              : spot (cena instrumentu bazowego), liczba
    K, T           : wektory strike'ów i zapadalności (po jednej wartości na opcję)
    r, q           : stopa wolna od ryzyka i stopa dywidendy
    kappa..v0      : pięć parametrów Hestona
    nodes, weights : punkty i wagi kwadratury (z gauss_legendre_nodes)

    Zwraca wektor cen call (po jednej na opcję).
    """
    # Dwa "prawdopodobieństwa" z teorii Hestona.
    P1 = _probability_j(1, S, K, T, r, q, kappa, theta, xi, rho, v0,
                        nodes, weights)
    P2 = _probability_j(2, S, K, T, r, q, kappa, theta, xi, rho, v0,
                        nodes, weights)

    # Wzór na cenę call: zdyskontowany spot * P1 minus zdyskontowany strike * P2.
    call = S * jnp.exp(-q * T) * P1 - K * jnp.exp(-r * T) * P2

    # Zabezpieczenie numeryczne: cena nie może być niższa niż wartość wewnętrzna
    # (ani ujemna). Dla call wartość wewnętrzna to max(zdysk. spot - zdysk. strike, 0).
    intrinsic_value = jnp.maximum(S * jnp.exp(-q * T) - K * jnp.exp(-r * T), 0.0)
    return jnp.maximum(call, intrinsic_value)


def make_pricer(n_quad: int, upper: float):
    """
    Zwraca gotową funkcję wyceny z "zaszytą" kwadraturą.

    Dzięki temu w innych miejscach wołamy po prostu:
        pricer = make_pricer(128, 200.0)
        ceny = pricer(S, K, T, r, q, kappa, theta, xi, rho, v0)
    bez ręcznego przekazywania punktów i wag. jax.jit kompiluje funkcję dla
    szybkości.
    """
    nodes, weights = gauss_legendre_nodes(n_quad, upper)

    def pricer(S, K, T, r, q, kappa, theta, xi, rho, v0):
        return heston_call_price(S, K, T, r, q, kappa, theta, xi, rho, v0,
                                 nodes, weights)

    return jax.jit(pricer)


if __name__ == "__main__":
    # Prosty test własny: czy ceny są sensowne?
    from config import QUAD_POINTS, QUAD_UPPER

    price = make_pricer(QUAD_POINTS, QUAD_UPPER)
    S = 100.0
    K = jnp.array([90.0, 100.0, 110.0])
    T = jnp.array([1.0, 1.0, 1.0])
    ceny = price(S, K, T, 0.03, 0.0, 2.0, 0.04, 0.5, -0.7, 0.04)
    print("Ceny call Hestona (S=100, r=3%):", np.asarray(ceny))

    # Sanity check: ceny powinny maleć wraz ze wzrostem strike'a.
    assert np.all(np.diff(np.asarray(ceny)) < 0), "ceny powinny maleć w strike"
    print("OK: ceny dodatnie i malejące w strike.")
