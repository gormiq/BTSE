"""
Wykres dodatkowy: krajobraz funkcji straty kalibracji na płaszczyźnie ξ–ρ.

Strata = średni kwadrat błędu między ceną modelu Hestona (funkcja
charakterystyczna) a ceną rynkową, przy pozostałych parametrach (κ, θ, v₀)
ustalonych. Na mapę możemy nałożyć:
  - chmurę posterioru (wariant 1) — pokazuje, że posterior leży w "dolinie",
  - trajektorię spadku gradientowego (wariant 2, "backward through diffeqsolve").

Styl ciemny, opisy po angielsku. Mapa kolorów Inferno: ciemny fiolet = mała
strata (dobre dopasowanie), jasny pomarańcz/żółty = duża strata.
"""
from __future__ import annotations

import os
import sys

import jax
import jax.numpy as jnp
import numpy as np
import plotly.graph_objects as go

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (RISK_FREE_RATE, DIVIDEND_YIELD, QUAD_POINTS, QUAD_UPPER,
                    TRUE_PARAMS, OUTPUT_DIR)  # noqa: E402
from model.heston_pricer import gauss_legendre_nodes, heston_call_price  # noqa: E402
from visualization import style as st  # noqa: E402

jax.config.update("jax_enable_x64", True)


def compute_loss_grid(df, fixed, xi_range=(0.15, 1.15), rho_range=(-0.95, -0.1),
                      n=90):
    """Zwraca (XI, RHO, LOSS) — siatka log-straty na płaszczyźnie ξ–ρ."""
    S = float(df["spot"].iloc[0])
    r = float(df["r"].iloc[0])
    q = float(df["q"].iloc[0])
    K = jnp.asarray(df["strike"].to_numpy(float))
    T = jnp.asarray(df["maturity"].to_numpy(float))
    mkt = jnp.asarray((df["market_price"] / S).to_numpy(float))
    nodes, weights = gauss_legendre_nodes(QUAD_POINTS, QUAD_UPPER)
    kappa, theta, v0 = fixed["kappa"], fixed["theta"], fixed["v0"]

    # Strata dla jednej pary (xi, rho): średni kwadrat różnicy między ceną
    # modelu a ceną rynkową (obie znormalizowane przez spot).
    def loss_at(xi, rho):
        call = heston_call_price(S, K, T, r, q, kappa, theta, xi, rho, v0,
                                 nodes, weights)
        return jnp.mean((call / S - mkt) ** 2)

    # Chcemy policzyć stratę dla całej SIATKI (xi, rho). Zamiast podwójnej pętli
    # po Pythonie używamy podwójnego jax.vmap (wektoryzacja na obu osiach):
    #   - wewnętrzny vmap przebiega po xi (oś 0), przy ustalonym rho,
    #   - zewnętrzny vmap przebiega po rho (oś 0).
    # Wynik to macierz strat o kształcie (liczba_rho, liczba_xi).
    loss_grid = jax.jit(jax.vmap(jax.vmap(loss_at, in_axes=(0, None)),
                                 in_axes=(None, 0)))
    xi = jnp.linspace(*xi_range, n)
    rho = jnp.linspace(*rho_range, n)
    LOSS = np.asarray(loss_grid(xi, rho))   # kształt (n_rho, n_xi)
    XI, RHO = np.asarray(xi), np.asarray(rho)
    return XI, RHO, LOSS


def _base_heatmap(XI, RHO, LOSS, title):
    fig = go.Figure()
    fig.add_trace(go.Heatmap(
        x=XI, y=RHO, z=np.log10(LOSS), colorscale="Inferno", zsmooth="best",
        colorbar=dict(title=dict(text="log₁₀ loss", side="right"),
                      tickfont=dict(color=st.MUTED), outlinecolor=st.GRID,
                      x=1.01, xanchor="left", len=0.74, y=0.45,
                      yanchor="middle"),
        hovertemplate="ξ=%{x:.3f}<br>ρ=%{y:.3f}<br>log₁₀L=%{z:.2f}<extra></extra>",
    ))
    fig.update_xaxes(st.axis("ξ  (vol-of-vol)"))
    fig.update_yaxes(st.axis("ρ  (correlation)"))
    # Legenda poziomo POD wykresem (wyśrodkowana) — nie koliduje ani z długim
    # tytułem na górze, ani z colorbarem po prawej.
    fig.update_layout(**st.dark_layout(
        title_text=title, height=820, width=940,
        margin=dict(l=70, r=95, t=80, b=120),
        legend=dict(orientation="h", x=0.5, y=-0.13, xanchor="center",
                    yanchor="top", bgcolor="rgba(6,8,15,0.65)",
                    bordercolor=st.GRID, borderwidth=1,
                    font=dict(color=st.FONT, size=12)),
    ))
    return fig


def plot_landscape_with_posterior(idata, df, fixed=None, out_html=None,
                                  show=False):
    """Wariant 1: mapa straty + chmura posterioru (ξ, ρ)."""
    fixed = fixed or {k: float(idata.posterior[k].values.mean())
                      for k in ["kappa", "theta", "v0"]}
    XI, RHO, LOSS = compute_loss_grid(df, fixed)
    fig = _base_heatmap(XI, RHO, LOSS,
                        "Calibration loss landscape (ξ–ρ) + posterior cloud")

    xi_post = idata.posterior["xi"].values.reshape(-1)
    rho_post = idata.posterior["rho"].values.reshape(-1)
    fig.add_trace(go.Scattergl(
        x=xi_post, y=rho_post, mode="markers",
        marker=dict(size=3, color=st.ACCENT, opacity=0.3),
        name="posterior samples"))
    fig.add_trace(go.Scatter(
        x=[TRUE_PARAMS["xi"]], y=[TRUE_PARAMS["rho"]], mode="markers",
        marker=dict(size=16, color=st.MEAN, symbol="star",
                    line=dict(width=1, color="#000")),
        name="ground truth"))
    fig.add_trace(go.Scatter(
        x=[float(np.mean(xi_post))], y=[float(np.mean(rho_post))],
        mode="markers", marker=dict(size=11, color=st.MARKET, symbol="x",
                                    line=dict(width=1)),
        name="posterior mean"))

    out_html = out_html or os.path.join(OUTPUT_DIR, "loss_landscape.html")
    fig.write_html(out_html)
    print(f"[viz] zapisano {out_html}")
    if show:
        fig.show()
    return fig


def plot_landscape_with_trajectory(df, trajectory, fixed=None,
                                   out_html=None, show=False):
    """Wariant 2: mapa straty + trajektoria spadku gradientowego."""
    fixed = fixed or {k: TRUE_PARAMS[k] for k in ["kappa", "theta", "v0"]}
    XI, RHO, LOSS = compute_loss_grid(df, fixed)
    fig = _base_heatmap(
        XI, RHO, LOSS,
        "Heston calibration — backward through diffeqsolve")

    traj = np.asarray(trajectory)
    fig.add_trace(go.Scatter(
        x=traj[:, 0], y=traj[:, 1], mode="lines+markers",
        line=dict(color=st.MEAN, width=2),
        marker=dict(size=4, color=st.MEAN),
        name="gradient-descent path"))
    fig.add_trace(go.Scatter(
        x=[traj[0, 0]], y=[traj[0, 1]], mode="markers",
        marker=dict(size=13, color=st.ACCENT, symbol="circle",
                    line=dict(width=1, color="#000")),
        name="start"))
    fig.add_trace(go.Scatter(
        x=[traj[-1, 0]], y=[traj[-1, 1]], mode="markers",
        marker=dict(size=16, color=st.MEAN, symbol="star",
                    line=dict(width=1, color="#000")),
        name="optimum"))
    fig.add_trace(go.Scatter(
        x=[TRUE_PARAMS["xi"]], y=[TRUE_PARAMS["rho"]], mode="markers",
        marker=dict(size=12, color=st.MARKET, symbol="x", line=dict(width=1)),
        name="ground truth"))

    out_html = out_html or os.path.join(OUTPUT_DIR, "diffrax_calibration.html")
    fig.write_html(out_html)
    print(f"[viz] zapisano {out_html}")
    if show:
        fig.show()
    return fig


if __name__ == "__main__":
    from inference.run_mcmc import load_idata
    from data.get_data import load_dataset
    plot_landscape_with_posterior(load_idata(), load_dataset())
