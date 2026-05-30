"""
Globalna konfiguracja projektu: Bayesowska kalibracja modelu Hestona.

Wszystkie moduły importują stałe stąd, aby parametry rynkowe, siatka opcji
i ustawienia MCMC były w jednym miejscu.
"""
from __future__ import annotations

import os

# --------------------------------------------------------------------------
# Ścieżki
# --------------------------------------------------------------------------
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT_DIR, "data")
OUTPUT_DIR = os.path.join(ROOT_DIR, "output")
OPTIONS_CSV = os.path.join(DATA_DIR, "spx_options.csv")
IDATA_NETCDF = os.path.join(OUTPUT_DIR, "posterior.nc")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --------------------------------------------------------------------------
# Parametry rynkowe (S&P 500)
# --------------------------------------------------------------------------
TICKER = "^SPX"          # alternatywnie "^GSPC" w yfinance
SPOT = 5000.0            # wartość domyślna gdy brak danych z API
RISK_FREE_RATE = 0.043   # r (roczna, ciągła kapitalizacja)
DIVIDEND_YIELD = 0.013   # q (roczna stopa dywidendy SPX)

# --------------------------------------------------------------------------
# Siatka opcji dla danych syntetycznych
# (moneyness K/S oraz zapadalności w latach)
# --------------------------------------------------------------------------
MONEYNESS_GRID = [0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15]
MATURITY_GRID = [0.08, 0.25, 0.50, 1.00]   # ~1M, 3M, 6M, 12M

# "Prawdziwe" parametry Hestona użyte do wygenerowania danych syntetycznych.
# Kalibracja powinna je odzyskać (z niepewnością posterioru).
TRUE_PARAMS = {
    "kappa": 2.0,    # tempo powrotu do średniej wariancji
    "theta": 0.04,   # długoterminowa wariancja (vol ~ 20%)
    "xi": 0.5,       # vol-of-vol
    "rho": -0.7,     # korelacja (ujemna -> skew dla akcji)
    "v0": 0.04,      # początkowa wariancja
}
# Poziom szumu rynkowego dodawany do cen syntetycznych (ułamek spotu).
SYNTHETIC_PRICE_NOISE = 0.0015

# --------------------------------------------------------------------------
# Ustawienia kwadratury do wyceny Hestona (całka z funkcji charakterystycznej)
# --------------------------------------------------------------------------
QUAD_POINTS = 128        # liczba węzłów Gaussa-Legendre'a
QUAD_UPPER = 200.0       # górna granica całkowania

# --------------------------------------------------------------------------
# Ustawienia MCMC (NUTS)
# --------------------------------------------------------------------------
MCMC_WARMUP = 600
MCMC_SAMPLES = 1000
MCMC_CHAINS = 2
MCMC_SEED = 0
MCMC_TARGET_ACCEPT = 0.9

# --------------------------------------------------------------------------
# Symulacja ścieżek SDE (diffrax) — wizualizacja
# --------------------------------------------------------------------------
PATH_HORIZON = 1.0       # lata
PATH_STEPS = 252         # kroki czasowe (dni handlowe)
PATH_COUNT = 60          # liczba ścieżek Monte Carlo
PATH_SEED = 42

# --------------------------------------------------------------------------
# Wizualizacja niepewności IV ("mgła")
# --------------------------------------------------------------------------
FOG_SURFACES = 25        # ile próbek posterioru nakładamy na wykres 3D
