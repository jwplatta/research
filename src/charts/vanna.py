"""Vanna exposure (VEX) bar chart."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

CHART_OUT_DIR = Path(__file__).parent.parent.parent / "out" / "greeks"


def plot_vanna_by_strike(
    vex: pd.DataFrame,
    spot: float,
    title: str = "Vanna Exposure (VEX) by Strike",
    subtitle: str = "",
) -> Path:
    """Bar chart of net vanna exposure by strike.

    Args:
        vex: DataFrame with columns [strike, net_vanna] from vanna_by_strike().
        spot: Current underlying price — drawn as a vertical reference line.
        title: Chart title.
        subtitle: Optional second line (e.g. snapshot timestamp).

    Returns:
        Path to the saved PNG.
    """
    df = vex.sort_values("strike").reset_index(drop=True)
    strikes = df["strike"].to_numpy()
    values = df["net_vanna"].to_numpy()

    colors = ["#2563eb" if v >= 0 else "#dc2626" for v in values]

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(strikes, values, width=4.0, color=colors, linewidth=0)

    ax.axvline(spot, color="#16a34a", linewidth=1.5, linestyle="--", label=f"Spot {spot:,.0f}")
    ax.axhline(0, color="#6b7280", linewidth=0.8)

    full_title = f"{title}\n{subtitle}" if subtitle else title
    ax.set_title(full_title, fontsize=11)
    ax.set_xlabel("Strike")
    ax.set_ylabel("Net VEX")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x/1e6:.1f}M" if abs(x) >= 1e6 else f"{x/1e3:.0f}K"))
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()

    CHART_OUT_DIR.mkdir(parents=True, exist_ok=True)
    slug = title.lower().replace(" ", "_").replace("/", "-").replace("(", "").replace(")", "")
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = CHART_OUT_DIR / f"{ts}_{slug}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Chart saved → {path}")
    return path
