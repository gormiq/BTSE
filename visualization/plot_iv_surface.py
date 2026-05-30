"""
Wykres 2: powierzchnia implied volatility 3D z "mgłą niepewności".

Dla kilkunastu próbek z posterioru liczymy modelową powierzchnię IV
(moneyness x zapadalność) i nakładamy je jako półprzezroczyste powierzchnie
(efekt mgły). Styl ciemny, opisy po angielsku.
"""
from __future__ import annotations

import os
import sys

import jax.numpy as jnp
import numpy as np
import plotly.graph_objects as go

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (  # noqa: E402
    RISK_FREE_RATE, DIVIDEND_YIELD, QUAD_POINTS, QUAD_UPPER, FOG_SURFACES,
    OUTPUT_DIR,
)
from model.heston_pricer import make_pricer  # noqa: E402
from model.black_scholes import implied_vol  # noqa: E402
from visualization import style as st  # noqa: E402


def _iv_surface_for_params(pricer, spot, moneyness, maturities, p):
    """Zwraca macierz IV (len(maturities) x len(moneyness)) dla parametrów p."""
    Mgrid, Tgrid = np.meshgrid(moneyness, maturities)
    K = jnp.asarray((Mgrid * spot).ravel())
    T = jnp.asarray(Tgrid.ravel())
    prices = pricer(spot, K, T, RISK_FREE_RATE, DIVIDEND_YIELD,
                    p["kappa"], p["theta"], p["xi"], p["rho"], p["v0"])
    iv = np.asarray(implied_vol(prices, spot, K, T,
                                RISK_FREE_RATE, DIVIDEND_YIELD))
    # Maskuj obszary bez sensownego implied vol (głęboko ITM / krótka
    # zapadalność, vega ~ 0) -> NaN, by uniknąć sztucznego "klifu".
    prices_np = np.asarray(prices)
    K_np, T_np = np.asarray(K), np.asarray(T)
    intrinsic = np.maximum(spot * np.exp(-DIVIDEND_YIELD * T_np)
                           - K_np * np.exp(-RISK_FREE_RATE * T_np), 0.0)
    time_value = prices_np - intrinsic
    bad = (time_value < 1e-3 * spot) | (iv <= 1.5e-3) | (iv >= 4.9)
    iv = np.where(bad, np.nan, iv)
    return iv.reshape(Mgrid.shape), Mgrid, Tgrid


def plot_iv_surface(idata, df, n_surfaces=FOG_SURFACES,
                    out_html=None, show=False):
    spot = float(df["spot"].iloc[0])
    moneyness = np.linspace(float(df["moneyness"].min()),
                            float(df["moneyness"].max()), 25)
    maturities = np.linspace(float(df["maturity"].min()),
                             float(df["maturity"].max()), 25)

    pricer = make_pricer(QUAD_POINTS, QUAD_UPPER)

    post = idata.posterior
    flat = {k: post[k].values.reshape(-1) for k in
            ["kappa", "theta", "xi", "rho", "v0"]}
    n_total = flat["kappa"].shape[0]
    rng = np.random.default_rng(0)
    idx = rng.choice(n_total, size=min(n_surfaces, n_total), replace=False)

    # jednolity, świecący błękit dla warstw mgły
    fog = [[0.0, st.ACCENT2], [1.0, st.ACCENT2]]

    fig = go.Figure()
    for j, ix in enumerate(idx):
        p = {k: float(flat[k][ix]) for k in flat}
        iv, Mgrid, Tgrid = _iv_surface_for_params(
            pricer, spot, moneyness, maturities, p)
        fig.add_trace(go.Surface(
            x=Mgrid, y=Tgrid, z=iv * 100.0,
            showscale=False, opacity=0.10, colorscale=fog,
            name="posterior samples (fog)" if j == 0 else None,
            showlegend=(j == 0), hoverinfo="skip",
        ))

    # powierzchnia średnia posterioru (wyraźna)
    p_mean = {k: float(np.mean(flat[k])) for k in flat}
    iv_mean, Mg, Tg = _iv_surface_for_params(
        pricer, spot, moneyness, maturities, p_mean)
    fig.add_trace(go.Surface(
        x=Mg, y=Tg, z=iv_mean * 100.0, opacity=0.92, showscale=True,
        colorscale=st.SURFACE_COLORSCALE, name="posterior mean", showlegend=True,
        colorbar=dict(title="IV %", tickfont=dict(color=st.MUTED),
                      outlinecolor=st.GRID, len=0.6),
        lighting=dict(ambient=0.6, diffuse=0.8, specular=0.2),
    ))

    # rynkowe IV jako punkty
    fig.add_trace(go.Scatter3d(
        x=df["moneyness"], y=df["maturity"], z=df["market_iv"] * 100.0,
        mode="markers",
        marker=dict(size=4, color=st.MARKET, symbol="circle",
                    line=dict(width=0.5, color="#000")),
        name="market IV"))

    fig.update_layout(**st.dark_layout(
        title_text="Implied volatility surface — posterior uncertainty fog",
        height=820, width=1050,
        scene=dict(
            xaxis=st.scene_axis("moneyness (K/S)"),
            yaxis=st.scene_axis("maturity (years)"),
            zaxis=st.scene_axis("implied vol (%)"),
            bgcolor=st.BG,
            camera=dict(eye=dict(x=1.6, y=-1.6, z=0.9)),
        ),
    ))

    out_html = out_html or os.path.join(OUTPUT_DIR, "iv_surface_fog.html")
    fig.write_html(out_html)
    print(f"[viz] zapisano {out_html}")
    if show:
        fig.show()
    return fig


if __name__ == "__main__":
    from inference.run_mcmc import load_idata
    from data.get_data import load_dataset

    plot_iv_surface(load_idata(), load_dataset())
