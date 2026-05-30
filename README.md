# Bayesowska kalibracja modelu Hestona do rynkowych cen opcji

Projekt z ekonometrii bayesowskiej. Zamiast klasycznej optymalizacji
(minimalizacja błędu dopasowania), **kalibrujemy 5 parametrów modelu Hestona
metodą MCMC (NUTS)** i otrzymujemy *pełny rozkład a posteriori* nad
parametrami — a więc również ich **niepewność** i **korelacje**.

## Model Hestona

Stochastyczna zmienność (miara ryzykowno-neutralna):

```
dS_t = (r - q) S_t dt + sqrt(v_t) S_t dW1_t
dv_t = κ (θ - v_t) dt + ξ sqrt(v_t) dW2_t
corr(dW1_t, dW2_t) = ρ
```

Kalibrowane parametry:

| Symbol | Znaczenie | Prior |
|--------|-----------|-------|
| κ (kappa) | tempo powrotu wariancji do średniej | LogNormal |
| θ (theta) | długoterminowa wariancja | LogNormal |
| ξ (xi)    | zmienność zmienności (vol-of-vol) | LogNormal |
| ρ (rho)   | korelacja ceny i wariancji | Uniform(-0.95, 0.5) |
| v₀ (v0)   | początkowa wariancja | LogNormal |

## Podejście bayesowskie

```
p_obs(K, T) / S  ~  Normal( p_Heston(K, T; κ,θ,ξ,ρ,v₀) / S ,  σ )
σ                ~  HalfNormal
```

- **Likelihood** korzysta z **półanalitycznej wyceny Hestona** przez całkę z
  funkcji charakterystycznej (sformułowanie *Little Heston Trap*), policzonej
  kwadraturą Gaussa–Legendre'a. Cała wycena jest w **JAX**, więc jest
  różniczkowalna — co jest konieczne dla gradientowego samplera **NUTS**.
- **Dlaczego nie symulacja Monte Carlo w likelihood?** Ceny z symulacji SDE są
  zaszumione, a NUTS potrzebuje gładkich gradientów. Symulację SDE (przez
  `diffrax`) wykorzystujemy osobno — do **wizualizacji ścieżek**.

## Stack technologiczny

| Biblioteka | Zastosowanie |
|------------|--------------|
| `numpyro` + NUTS | próbkowanie posterioru (MCMC) |
| `jax` | różniczkowalna wycena Hestona (funkcja charakterystyczna) |
| `diffrax` | różniczkowalna symulacja ścieżek SDE (wizualizacja) |
| `financepy` | niezależna wycena Black–Scholes / kontrola danych |
| `arviz` | diagnostyka MCMC (R-hat, ESS, trace) |
| `plotly` | interaktywne wykresy 3D |
| `yfinance` | pobranie danych rynkowych (spot SPX) |

## Struktura projektu

```
BTSE-1/
├── config.py                 # parametry rynkowe, siatka opcji, ustawienia MCMC
├── data/
│   ├── get_data.py           # pobranie / generacja danych opcyjnych SPX
│   └── spx_options.csv        # zapisany łańcuch opcji (po uruchomieniu)
├── model/
│   ├── heston_pricer.py      # wycena Hestona (funkcja charakterystyczna, JAX)
│   ├── black_scholes.py      # ceny BS + inwersja do implied vol (JAX)
│   ├── heston_paths.py       # symulacja ścieżek SDE (diffrax)
│   └── likelihood.py         # model probabilistyczny numpyro (priory + likelihood)
├── inference/
│   └── run_mcmc.py           # próbkowanie NUTS -> arviz InferenceData (.nc)
├── visualization/
│   ├── plot_paths.py         # ścieżki Monte Carlo (cena + wariancja)
│   ├── plot_iv_surface.py    # powierzchnia IV 3D: "mgła niepewności"
│   ├── plot_corner.py        # corner plot 5 parametrów + korelacje
│   ├── plot_trace.py         # trace ploty MCMC (diagnostyka)
│   └── plot_ppc.py           # posterior predictive check (model vs rynek)
├── output/                   # wyniki: wykresy .html/.png, posterior.nc
├── main.py                   # główny pipeline
├── requirements.txt
└── README.md
```

## Instalacja

```bash
# (zalecane środowisko z Pythonem 3.11)
conda create -n heston -c conda-forge python=3.11
conda activate heston
pip install -r requirements.txt
```

## Uruchomienie

```bash
python main.py            # pełny przebieg (dane -> MCMC -> 5 wykresów)
python main.py --quick    # szybki, mały MCMC (test end-to-end)
python main.py --skip-mcmc  # tylko wykresy z zapisanego posterioru
```

Można też testować moduły pojedynczo:

```bash
python -m model.heston_pricer     # test wyceny
python -m model.black_scholes     # test inwersji implied vol
python -m model.heston_paths      # test symulacji ścieżek
python -m data.get_data           # generacja danych
python -m inference.run_mcmc      # krótki przebieg MCMC
```

## Wyniki (katalog `output/`)

1. **`paths.html`** — ścieżki Monte Carlo ceny i wariancji z modelu Hestona.
2. **`iv_surface_fog.html`** — powierzchnia implied volatility 3D; kilkanaście
   półprzezroczystych powierzchni z różnych próbek posterioru tworzy
   **„mgłę niepewności"**, a punkty to rynkowe IV.
3. **`corner.html`** — rozkłady brzegowe i korelacje wszystkich 5 parametrów
   (czerwone znaczniki: wartości prawdziwe użyte do danych syntetycznych).
4. **`trace.png`** + **`mcmc_summary.csv`** — diagnostyka MCMC (trace, R-hat, ESS).
5. **`ppc.html`** / **`ppc_scatter.html`** — posterior predictive check:
   ceny modelu (z przedziałem wiarygodnym 94%) vs ceny rynkowe.

## Dane

Domyślnie projekt **generuje dane syntetyczne** z modelu Hestona o znanych
parametrach (`config.TRUE_PARAMS`) i dodaje szum rynkowy — dzięki czemu można
sprawdzić, czy kalibracja **odzyskuje prawdę** (z niepewnością). Spot S&P 500
jest pobierany przez `yfinance`, jeśli API jest dostępne (w przeciwnym razie
używana jest wartość domyślna z `config.py`). Realne łańcuchy opcji SPX są
przez `yfinance` zwykle niedostępne, stąd nacisk na spójny zestaw syntetyczny.

## Uwaga metodologiczna

Kalibracja bayesowska daje przewagę nad punktową optymalizacją: zamiast jednego
„najlepszego" wektora parametrów otrzymujemy **rozkład** odzwierciedlający to,
jak dobrze dane identyfikują każdy parametr. Model Hestona jest znany ze słabej
identyfikowalności niektórych kombinacji (np. κ–θ, ξ–ρ) — co tutaj widać wprost
jako **korelacje na corner plot** i szerokość „mgły" na powierzchni IV.
