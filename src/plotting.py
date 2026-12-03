"""Publication-grade Matplotlib templates with consistent optimizer palette."""

from __future__ import annotations

from typing import Dict, Optional
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


OPTIMIZER_COLORS: Dict[str, str] = {
    "gd": "#475569",
    "signgd": "#ea580c",
    "signgd_unscaled": "#ea580c",
    "signgd_scaled": "#c2410c",
    "rmsprop": "#2563eb",
    "muon": "#dc2626",
    "muon_unscaled": "#dc2626",
    "muon_scaled": "#991b1b",
    "shampoo_1s": "#0d9488",
    "shampoo_1s_left": "#0d9488",
    "shampoo_1s_right": "#14b8a6",
    "shampoo_2s": "#7c3aed",
    "soap": "#16a34a",
    "soap_k10": "#15803d",
    "hyperball": "#db2777",
    "hyperball_gd": "#be185d",
    "hyperball_muon": "#db2777",
}

OPTIMIZER_LABELS: Dict[str, str] = {
    "gd": "GD",
    "signgd_unscaled": "SignGD (Unscaled)",
    "signgd_scaled": "SignGD (Scaled)",
    "rmsprop": "RMSProp",
    "muon_unscaled": "Muon (Unscaled)",
    "muon_scaled": "Muon (Scaled)",
    "shampoo_1s": "Shampoo-1S",
    "shampoo_1s_left": "Shampoo-1S (Left)",
    "shampoo_1s_right": "Shampoo-1S (Right)",
    "shampoo_2s": "Shampoo-2S",
    "soap": "SOAP (k=1)",
    "soap_k10": "SOAP (k=10)",
    "hyperball_gd": "Hyperball-GD",
    "hyperball_muon": "Hyperball-Muon",
}

OPTIMIZER_LINESTYLES: Dict[str, str] = {
    "gd": "-",
    "signgd_unscaled": "-",
    "signgd_scaled": "--",
    "rmsprop": "-",
    "muon_unscaled": "-",
    "muon_scaled": "--",
    "shampoo_1s": "-",
    "shampoo_1s_left": "-",
    "shampoo_1s_right": ":",
    "shampoo_2s": "-",
    "soap": "-",
    "soap_k10": "--",
    "hyperball_gd": "--",
    "hyperball_muon": "-",
}


def get_color(opt_name: str) -> str:
    return OPTIMIZER_COLORS.get(opt_name, "#334155")


def get_label(opt_name: str) -> str:
    return OPTIMIZER_LABELS.get(opt_name, opt_name)


def get_linestyle(opt_name: str) -> str:
    return OPTIMIZER_LINESTYLES.get(opt_name, "-")


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#fafafa",
            "axes.edgecolor": "#cbd5e1",
            "axes.grid": True,
            "grid.color": "#e2e8f0",
            "grid.linestyle": "-",
            "grid.linewidth": 0.7,
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.framealpha": 0.9,
            "lines.linewidth": 1.8,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
        }
    )


def add_eos_reference_line(
    ax: plt.Axes,
    lr: float,
    label: Optional[str] = None,
    normalized: bool = False,
) -> None:
    """Draw dashed horizontal 2/eta (or 2.0 if normalized) reference line."""
    y = 2.0 if normalized else (2.0 / lr)
    lbl = label if label is not None else (r"$\eta S_{\mathrm{eff}} = 2$" if normalized else r"$2 / \eta$")
    ax.axhline(y, color="#0f172a", linestyle="--", linewidth=1.2, alpha=0.75, label=lbl)


def save_figure(fig: plt.Figure, path: str, dpi: int = 160) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path
