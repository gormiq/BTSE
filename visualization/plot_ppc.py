"""
Wykres 5: posterior predictive check — model vs dane rynkowe.

Pasmo wiarygodne 94% modelu vs obserwowane ceny rynkowe, per zapadalność,
oraz panel "observed vs predicted". Styl ciemny, opisy po angielsku.
"""
from __future__ import annotations

import os
import sys

import arviz as az
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import OUTPUT_DIR  # noqa: E402
from visualization import style as st  # noqa: E402


def _rgba(hex_color, a):
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{a})"


def plot_ppc(idata, df, out_html=None, show=False):
    spot = float(df["spot"].iloc[0])
    ppc = idata.posterior_predictive["obs"].values
    ppc = ppc.reshape(-1, ppc.shape[-1]) * spot
    pred_mean = ppc.mean(axis=0)
    hdi = az.hdi(ppc, hdi_prob=0.94)
    lo, hi = hdi[:, 0], hdi[:, 1]

    df = df.reset_index(drop=True).copy()
    df["pred_mean"] = pred_mean
    df["pred_lo"] = lo
    df["pred_hi"] = hi

    maturities = sorted(df["maturity"].unique())
    fig = make_subplots(
        rows=1, cols=len(maturities),
        subplot_titles=[f"T = {m:.2f} y" for m in maturities],
        shared_yaxes=False, horizontal_spacing=0.05,
    )
    # Jeden panel na zapadalność.
    for c, m in enumerate(maturities, start=1):
        sub = df[df["maturity"] == m].sort_values("strike")
        k = sub["strike"].values
        # Pasmo 94% HDI rysujemy jako zamknięty wielokąt: idziemy po strike'ach
        # w przód po górnej granicy (pred_hi), a potem w tył po dolnej (pred_lo).
        # Sklejenie [hi, odwrócone lo] zamyka obszar, który wypełniamy kolorem.
        fig.add_trace(go.Scatter(
            x=np.concatenate([k, k[::-1]]),
            y=np.concatenate([sub["pred_hi"].values, sub["pred_lo"].values[::-1]]),
            fill="toself", fillcolor=_rgba(st.ACCENT2, 0.25),
            line=dict(color="rgba(0,0,0,0)"), showlegend=(c == 1),
            name="94% HDI (model)"), row=1, col=c)
        fig.add_trace(go.Scatter(
            x=sub["strike"], y=sub["pred_mean"], mode="lines",
            line=dict(color=st.ACCENT, width=2.5), showlegend=(c == 1),
            name="model mean"), row=1, col=c)
        fig.add_trace(go.Scatter(
            x=sub["strike"], y=sub["market_price"], mode="markers",
            marker=dict(color=st.MARKET, size=7,
                        line=dict(width=0.5, color="#000")),
            showlegend=(c == 1), name="market"), row=1, col=c)
        fig.update_xaxes(st.axis("strike"), row=1, col=c)
    fig.update_yaxes(st.axis("call price"), row=1, col=1)
    for c in range(2, len(maturities) + 1):
        fig.update_yaxes(st.axis(), row=1, col=c)
    fig.update_layout(**st.dark_layout(
        height=480, width=370 * len(maturities),
        title_text="Posterior predictive check — model vs market prices"))
    for ann in fig.layout.annotations:
        ann.font.color = st.FONT

    out_html = out_html or os.path.join(OUTPUT_DIR, "ppc.html")
    fig.write_html(out_html)
    print(f"[viz] zapisano {out_html}")

    # observed vs predicted
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        x=df["market_price"], y=df["pred_mean"],
        error_y=dict(type="data", symmetric=False,
                     array=df["pred_hi"] - df["pred_mean"],
                     arrayminus=df["pred_mean"] - df["pred_lo"],
                     color=_rgba(st.ACCENT2, 0.5), thickness=1),
        mode="markers", marker=dict(color=st.ACCENT, size=8,
                                    line=dict(width=0.5, color="#000")),
        name="options"))
    lim = [0, float(df["market_price"].max()) * 1.05]
    fig2.add_trace(go.Scatter(x=lim, y=lim, mode="lines",
                              line=dict(dash="dash", color=st.MARKET, width=2),
                              name="ideal (y = x)"))
    fig2.update_xaxes(st.axis("market price"))
    fig2.update_yaxes(st.axis("model price (posterior mean)"))
    fig2.update_layout(**st.dark_layout(
        title_text="Observed vs predicted prices (94% HDI)",
        height=620, width=680))
    out_html2 = os.path.join(OUTPUT_DIR, "ppc_scatter.html")
    fig2.write_html(out_html2)
    print(f"[viz] zapisano {out_html2}")

    if show:
        fig.show()
        fig2.show()
    return fig, fig2


if __name__ == "__main__":
    from inference.run_mcmc import load_idata
    from data.get_data import load_dataset
    plot_ppc(load_idata(), load_dataset())
