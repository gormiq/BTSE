"""
Wspólny, ciemny ("clean dark") motyw dla wszystkich wykresów plotly oraz
pomocnicze palety kolorów. Cały tekst widoczny na wykresach jest po angielsku.
"""
from __future__ import annotations

from plotly.colors import sample_colorscale

# --- paleta -----------------------------------------------------------------
BG = "#06080f"                    # tło (prawie czarne)
PANEL = "#06080f"
GRID = "rgba(255,255,255,0.07)"   # subtelna siatka
AXIS = "rgba(255,255,255,0.18)"
FONT = "#e6e9f0"
MUTED = "#9aa3b8"
TITLE = "#ffffff"

ACCENT = "#19e3c2"                # teal — główny akcent (histogramy)
ACCENT2 = "#6ea8ff"              # błękit — drugi akcent (mgła/pasma)
TRUTH = "#ff4d6d"                # róż-czerwony — wartości prawdziwe
MARKET = "#ffd23f"              # złoty — punkty rynkowe
MEAN = "#ffffff"                # biały — linie/powierzchnie średnie

# żywa skala dla wielu ścieżek/powierzchni
PATH_COLORSCALE = "Turbo"
SURFACE_COLORSCALE = "Plasma"

FONT_FAMILY = "Inter, Segoe UI, Helvetica, Arial, sans-serif"


def dark_layout(**kwargs):
    """Bazowy layout ciemnego motywu (do fig.update_layout(**dark_layout()))."""
    base = dict(
        paper_bgcolor=BG,
        plot_bgcolor=PANEL,
        font=dict(color=FONT, family=FONT_FAMILY, size=13),
        title=dict(font=dict(color=TITLE, size=22), x=0.04, xanchor="left"),
        margin=dict(l=70, r=40, t=90, b=60),
        legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor=GRID, borderwidth=1,
                    font=dict(color=FONT)),
        colorway=[ACCENT, ACCENT2, MARKET, TRUTH, "#c792ea", "#ff9e64"],
    )
    base.update(kwargs)
    return base


def axis(title=None):
    """Styl osi 2D."""
    return dict(title=title, gridcolor=GRID, zerolinecolor=GRID,
                linecolor=AXIS, color=MUTED, showline=True, ticks="outside",
                tickcolor=AXIS)


def scene_axis(title=None):
    """Styl osi sceny 3D."""
    return dict(title=title, gridcolor=GRID, zerolinecolor=GRID,
                backgroundcolor=BG, showbackground=True, color=MUTED)


def gradient_colors(values, colorscale=PATH_COLORSCALE):
    """
    Zwraca listę kolorów (rgb) zmapowanych z wartości `values` przez skalę.
    Używane do kolorowania każdej ścieżki wg jej wartości końcowej -> efekt
    gładkiego gradientu ("glow") na czarnym tle.
    """
    import numpy as np
    v = np.asarray(values, dtype=float)
    if v.max() > v.min():
        norm = (v - v.min()) / (v.max() - v.min())
    else:
        norm = np.full_like(v, 0.5)
    return sample_colorscale(colorscale, list(norm))
