"""
Wykres 3: corner plot — rozkłady brzegowe 5 parametrów Hestona i ich korelacje.

Styl ciemny, opisy po angielsku. Przekątna: histogramy brzegowe; dolny trójkąt:
scatter (korelacje) + prawdziwa wartość; górny trójkąt: współczynnik korelacji.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import TRUE_PARAMS, OUTPUT_DIR  # noqa: E402
from model.likelihood import PARAM_NAMES  # noqa: E402
from visualization import style as st  # noqa: E402

_LABELS = {"kappa": "κ", "theta": "θ", "xi": "ξ", "rho": "ρ", "v0": "v₀"}


def plot_corner(idata, truth=TRUE_PARAMS, out_html=None, show=False):
    post = idata.posterior
    # Spłaszczamy próbki posterioru: dla każdego parametru jeden długi wektor.
    flat = {k: post[k].values.reshape(-1) for k in PARAM_NAMES}
    n = len(PARAM_NAMES)

    # Siatka n x n paneli (każdy parametr vs każdy parametr).
    fig = make_subplots(
        rows=n, cols=n, horizontal_spacing=0.012, vertical_spacing=0.012,
        column_titles=[_LABELS[p] for p in PARAM_NAMES],
        row_titles=[_LABELS[p] for p in PARAM_NAMES],
    )

    # Przechodzimy po wszystkich parach paneli (i = wiersz, j = kolumna).
    # Corner plot ma trzy rodzaje paneli:
    #   - PRZEKĄTNA (i == j): histogram rozkładu jednego parametru,
    #   - DOLNY TRÓJKĄT (i > j): wykres punktowy pary parametrów (korelacja),
    #   - GÓRNY TRÓJKĄT (i < j): liczbowy współczynnik korelacji.
    for i, pi in enumerate(PARAM_NAMES):
        for j, pj in enumerate(PARAM_NAMES):
            r, c = i + 1, j + 1
            if i == j:
                # --- przekątna: histogram brzegowy parametru pi ---
                fig.add_trace(go.Histogram(
                    x=flat[pi], nbinsx=45, marker_color=st.ACCENT,
                    marker_line_width=0, opacity=0.9,
                    showlegend=False), row=r, col=c)
                if truth and pi in truth:
                    # pionowa czerwona linia = wartość prawdziwa
                    fig.add_vline(x=truth[pi], line_color=st.TRUTH,
                                  line_width=2, row=r, col=c)
            elif i > j:
                # --- dolny trójkąt: chmura punktów (pj na osi X, pi na osi Y) ---
                fig.add_trace(go.Scattergl(
                    x=flat[pj], y=flat[pi], mode="markers",
                    marker=dict(size=2.4, color=st.ACCENT2, opacity=0.22),
                    showlegend=False), row=r, col=c)
                if truth and pi in truth and pj in truth:
                    # czerwony X = wartości prawdziwe obu parametrów
                    fig.add_trace(go.Scattergl(
                        x=[truth[pj]], y=[truth[pi]], mode="markers",
                        marker=dict(size=9, color=st.TRUTH, symbol="x",
                                    line=dict(width=1)),
                        showlegend=False), row=r, col=c)
            else:
                # --- górny trójkąt: sam współczynnik korelacji jako tekst ---
                corr = np.corrcoef(flat[pj], flat[pi])[0, 1]
                strong = abs(corr) > 0.5
                fig.add_trace(go.Scatter(
                    x=[0.5], y=[0.5], mode="text",
                    text=[f"ρ = {corr:+.2f}"],
                    textfont=dict(size=17,
                                  color=st.TRUTH if strong else st.MUTED),
                    showlegend=False), row=r, col=c)
                fig.update_xaxes(visible=False, range=[0, 1], row=r, col=c)
                fig.update_yaxes(visible=False, range=[0, 1], row=r, col=c)

    # styl osi (tylko dla widocznych paneli)
    for i in range(n):
        for j in range(n):
            if i >= j:
                fig.update_xaxes(st.axis(), row=i + 1, col=j + 1)
                fig.update_yaxes(st.axis(), row=i + 1, col=j + 1)

    fig.update_layout(**st.dark_layout(
        height=1120, width=1120, bargap=0.03,
        title_text="Posterior corner plot — Heston parameters "
                   "(red = ground truth)",
    ))
    # legenda objaśniająca (proxy traces)
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers",
                             marker=dict(color=st.ACCENT, size=10),
                             name="posterior"))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers",
                             marker=dict(color=st.TRUTH, size=10, symbol="x"),
                             name="ground truth"))
    fig.update_layout(showlegend=True,
                      legend=dict(x=0.78, y=0.97, bgcolor="rgba(0,0,0,0)",
                                  font=dict(color=st.FONT)))
    for ann in fig.layout.annotations:
        ann.font.color = st.TITLE
        ann.font.size = 18

    out_html = out_html or os.path.join(OUTPUT_DIR, "corner.html")
    fig.write_html(out_html)
    print(f"[viz] zapisano {out_html}")
    if show:
        fig.show()
    return fig


if __name__ == "__main__":
    from inference.run_mcmc import load_idata
    plot_corner(load_idata())
