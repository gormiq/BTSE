"""
Wykres 4: trace ploty MCMC jako diagnostyka (arviz + matplotlib).

Styl ciemny, opisy po angielsku. Zapis do PNG + tabela diagnostyczna (R-hat, ESS).
"""
from __future__ import annotations

import os
import sys

import arviz as az
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from cycler import cycler  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import OUTPUT_DIR  # noqa: E402
from model.likelihood import PARAM_NAMES  # noqa: E402
from visualization import style as st  # noqa: E402

# --- ciemny motyw matplotlib ------------------------------------------------
_BG = "#06080f"
plt.style.use("dark_background")
plt.rcParams.update({
    "figure.facecolor": _BG,
    "axes.facecolor": _BG,
    "savefig.facecolor": _BG,
    "axes.edgecolor": "#3a4254",
    "grid.color": "#1c2230",
    "text.color": "#e6e9f0",
    "axes.labelcolor": "#9aa3b8",
    "xtick.color": "#9aa3b8",
    "ytick.color": "#9aa3b8",
    "axes.titlecolor": "#ffffff",
    "font.family": "sans-serif",
    "axes.prop_cycle": cycler(color=[st.ACCENT, st.MARKET, st.ACCENT2,
                                     st.TRUTH]),
})


def plot_trace(idata, out_png=None, show=False):
    var_names = PARAM_NAMES + ["sigma"]
    axes = az.plot_trace(idata, var_names=var_names, compact=False,
                         figsize=(12, 2.2 * len(var_names)),
                         trace_kwargs={"alpha": 0.85},
                         plot_kwargs={"alpha": 0.9})
    fig = axes.ravel()[0].figure
    fig.patch.set_facecolor(_BG)
    for ax in axes.ravel():
        ax.set_facecolor(_BG)
        ax.grid(True, alpha=0.25)
    fig.suptitle("MCMC trace plots (NUTS) — diagnostics",
                 fontsize=16, color="#ffffff", y=1.005)
    fig.tight_layout()

    out_png = out_png or os.path.join(OUTPUT_DIR, "trace.png")
    fig.savefig(out_png, dpi=130, bbox_inches="tight", facecolor=_BG)
    print(f"[viz] zapisano {out_png}")

    summary = az.summary(idata, var_names=var_names, kind="all", round_to=4)
    summary_path = os.path.join(OUTPUT_DIR, "mcmc_summary.csv")
    summary.to_csv(summary_path)
    print(f"[viz] zapisano diagnostykę {summary_path}")
    print(summary[["mean", "sd", "hdi_3%", "hdi_97%", "r_hat", "ess_bulk"]])

    if show:
        plt.show()
    plt.close(fig)
    return summary


if __name__ == "__main__":
    from inference.run_mcmc import load_idata
    plot_trace(load_idata())
