"""
Wykres 1: ścieżki Monte Carlo modelu Hestona (cena oraz wariancja).

Styl: ciemne tło, każda ścieżka kolorowana gradientem wg wartości końcowej
(efekt "glow"), biała ścieżka średnia. Opisy po angielsku.
"""
from __future__ import annotations

import os
import sys

import jax
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (  # noqa: E402
    SPOT, RISK_FREE_RATE, DIVIDEND_YIELD, TRUE_PARAMS, PATH_HORIZON,
    PATH_STEPS, PATH_COUNT, PATH_SEED, OUTPUT_DIR,
)
from model.heston_paths import simulate_paths  # noqa: E402
from visualization import style as st  # noqa: E402


def plot_paths(params=None, spot=SPOT, n_paths=PATH_COUNT,
               out_html=None, show=False):
    params = params or TRUE_PARAMS
    key = jax.random.PRNGKey(PATH_SEED)
    t, S, v = simulate_paths(
        key, spot, RISK_FREE_RATE, DIVIDEND_YIELD,
        params["kappa"], params["theta"], params["xi"],
        params["rho"], params["v0"],
        PATH_HORIZON, PATH_STEPS, n_paths,
    )
    t = np.asarray(t)
    S = np.asarray(S)
    v = np.asarray(v)

    # kolory ścieżek wg wartości końcowej -> gradient
    s_colors = st.gradient_colors(S[:, -1], st.PATH_COLORSCALE)
    v_colors = st.gradient_colors(v[:, -1], st.PATH_COLORSCALE)

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        subplot_titles=("Price  S<sub>t</sub>", "Variance  v<sub>t</sub>"),
        vertical_spacing=0.10,
    )

    for i in range(n_paths):
        fig.add_trace(go.Scatter(
            x=t, y=S[i], mode="lines",
            line=dict(width=1.1, color=s_colors[i]),
            opacity=0.55, showlegend=False, hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=t, y=S.mean(axis=0), mode="lines",
        line=dict(width=3, color=st.MEAN), name="mean path"), row=1, col=1)

    for i in range(n_paths):
        fig.add_trace(go.Scatter(
            x=t, y=v[i], mode="lines",
            line=dict(width=1.1, color=v_colors[i]),
            opacity=0.5, showlegend=False, hoverinfo="skip"), row=2, col=1)
    fig.add_trace(go.Scatter(
        x=t, y=v.mean(axis=0), mode="lines",
        line=dict(width=3, color=st.MEAN), name="mean variance"), row=2, col=1)
    fig.add_hline(y=params["theta"], line_dash="dot", line_color=st.MARKET,
                  annotation_text="θ (long-run variance)",
                  annotation_font_color=st.MARKET, row=2, col=1)

    fig.update_xaxes(st.axis(), row=1, col=1)
    fig.update_xaxes(st.axis("time (years)"), row=2, col=1)
    fig.update_yaxes(st.axis("price"), row=1, col=1)
    fig.update_yaxes(st.axis("variance"), row=2, col=1)
    fig.update_layout(**st.dark_layout(
        height=820, width=1050,
        title_text=f"Heston model — {n_paths} Monte Carlo paths",
    ))
    # kolor tytułów paneli
    for ann in fig.layout.annotations:
        ann.font.color = st.FONT

    out_html = out_html or os.path.join(OUTPUT_DIR, "paths.html")
    fig.write_html(out_html)
    print(f"[viz] zapisano {out_html}")
    if show:
        fig.show()
    return fig


if __name__ == "__main__":
    plot_paths()
