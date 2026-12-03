"""Visualizations for the hourly call wall dataset and k-means clusters.

Produces 6 plots saved to out/gex_walls/viz/:
  1. scatter_dist_vs_gex.png     — dist_to_wall vs gex_at_wall, colored by cluster, sized by VIX
  2. dist_to_wall_by_hour.png    — dist_to_wall distribution per hour, faceted by cluster
  3. cluster_by_month.png        — stacked bar: cluster composition per calendar month
  4. gex_profile_by_cluster.png  — avg GEX at wall-10, wall, wall+10 per cluster
  5. vix_vs_atm_iv.png           — VIX vs ATM IV scatter, colored by cluster
  6. dist_to_zgl_kde.png         — KDE of dist_to_zgl per cluster
"""

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

OUT_DIR = Path("out/gex_walls/viz")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLUSTER_COLORS = {0: "#2196F3", 1: "#F44336", 2: "#4CAF50", 3: "#9E9E9E"}
CLUSTER_LABELS = {
    0: "Gamma Pin",
    1: "Trending Down",
    2: "Normal/Active",
    3: "Dec artifact",
}
FEATURES = [
    "dist_to_wall", "dist_to_zgl", "vix", "atm_iv",
    "iv_25d_call", "iv_25d_put",
    "gex_at_wall", "gex_wall_p10", "gex_wall_m10", "spy_vol_zscore",
]


def load_and_cluster(path: str = "out/gex_walls/call_wall_hourly.csv"):
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    mask = df[FEATURES].notna().all(axis=1)
    X = df[mask][FEATURES].copy()
    scaler = StandardScaler()
    km = KMeans(n_clusters=4, random_state=42, n_init=10)
    df.loc[mask, "cluster"] = km.fit_predict(scaler.fit_transform(X))
    df["cluster"] = df["cluster"].astype("Int64")
    return df[mask].copy()


# ---------------------------------------------------------------------------
# 1. Scatter: dist_to_wall vs gex_at_wall
# ---------------------------------------------------------------------------
def plot_scatter_dist_vs_gex(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))

    for c, grp in df.groupby("cluster"):
        label = f"{CLUSTER_LABELS[c]} (n={len(grp)})"
        sizes = (grp["vix"] / grp["vix"].max() * 200).clip(20, 300)
        ax.scatter(
            grp["dist_to_wall"],
            grp["gex_at_wall"] / 1e9,
            c=CLUSTER_COLORS[c],
            s=sizes,
            alpha=0.55,
            label=label,
            edgecolors="none",
        )

    ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.4)
    ax.set_xlabel("Distance to Call Wall (pts)")
    ax.set_ylabel("GEX at Call Wall (B)")
    ax.set_title("Call Wall: Distance vs GEX Magnitude\n(point size = VIX)")
    ax.legend(framealpha=0.9)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "scatter_dist_vs_gex.png", dpi=150)
    plt.close(fig)
    print("  saved scatter_dist_vs_gex.png")


# ---------------------------------------------------------------------------
# 2. dist_to_wall by hour, faceted by cluster
# ---------------------------------------------------------------------------
def plot_dist_by_hour(df: pd.DataFrame) -> None:
    clusters = sorted(df["cluster"].dropna().unique())
    fig, axes = plt.subplots(1, len(clusters), figsize=(14, 5), sharey=True)

    hours = sorted(df["hour"].unique())
    for ax, c in zip(axes, clusters):
        grp = df[df["cluster"] == c]
        data_by_hour = [grp[grp["hour"] == h]["dist_to_wall"].values for h in hours]
        bp = ax.boxplot(
            data_by_hour,
            labels=hours,
            patch_artist=True,
            medianprops=dict(color="black", linewidth=1.5),
        )
        for patch in bp["boxes"]:
            patch.set_facecolor(CLUSTER_COLORS[c])
            patch.set_alpha(0.7)
        ax.set_title(f"{CLUSTER_LABELS[c]}\n(n={len(grp)})", fontsize=10)
        ax.set_xlabel("Hour (ET)")
        if ax == axes[0]:
            ax.set_ylabel("Distance to Call Wall (pts)")

    fig.suptitle("Distance to Call Wall by Hour of Day", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "dist_to_wall_by_hour.png", dpi=150)
    plt.close(fig)
    print("  saved dist_to_wall_by_hour.png")


# ---------------------------------------------------------------------------
# 3. Cluster composition by month (stacked bar)
# ---------------------------------------------------------------------------
def plot_cluster_by_month(df: pd.DataFrame) -> None:
    df2 = df.copy()
    df2["month"] = df2["date"].dt.to_period("M")
    ct = pd.crosstab(df2["month"], df2["cluster"])
    ct.columns = [CLUSTER_LABELS[c] for c in ct.columns]

    fig, ax = plt.subplots(figsize=(12, 5))
    colors = [CLUSTER_COLORS[c] for c in sorted(CLUSTER_COLORS)]
    ct.plot(kind="bar", stacked=True, ax=ax, color=colors, width=0.75, edgecolor="white")

    ax.set_xlabel("")
    ax.set_ylabel("Count (hourly observations)")
    ax.set_title("Cluster Composition by Month")
    ax.set_xticklabels([str(p) for p in ct.index], rotation=45, ha="right")
    ax.legend(loc="upper left", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "cluster_by_month.png", dpi=150)
    plt.close(fig)
    print("  saved cluster_by_month.png")


# ---------------------------------------------------------------------------
# 4. GEX profile around call wall by cluster
# ---------------------------------------------------------------------------
def plot_gex_profile(df: pd.DataFrame) -> None:
    clusters = sorted(df["cluster"].dropna().unique())
    x = np.array([-10, 0, 10])
    x_labels = ["Wall − 10", "At Wall", "Wall + 10"]
    width = 0.18
    offsets = np.linspace(-(len(clusters) - 1) * width / 2, (len(clusters) - 1) * width / 2, len(clusters))

    fig, ax = plt.subplots(figsize=(8, 5))
    for offset, c in zip(offsets, clusters):
        grp = df[df["cluster"] == c]
        means = [
            grp["gex_wall_m10"].mean() / 1e9,
            grp["gex_at_wall"].mean() / 1e9,
            grp["gex_wall_p10"].mean() / 1e9,
        ]
        ax.bar(
            np.arange(3) + offset, means, width=width,
            color=CLUSTER_COLORS[c], alpha=0.85,
            label=f"{CLUSTER_LABELS[c]} (n={len(grp)})",
        )

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels(x_labels)
    ax.set_ylabel("Average Net GEX (B)")
    ax.set_title("GEX Structure Around Call Wall by Cluster")
    ax.legend(framealpha=0.9)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "gex_profile_by_cluster.png", dpi=150)
    plt.close(fig)
    print("  saved gex_profile_by_cluster.png")


# ---------------------------------------------------------------------------
# 5. VIX vs ATM IV scatter
# ---------------------------------------------------------------------------
def plot_vix_vs_atm_iv(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))

    for c, grp in df.groupby("cluster"):
        ax.scatter(
            grp["vix"], grp["atm_iv"],
            c=CLUSTER_COLORS[c], alpha=0.45, s=25,
            label=f"{CLUSTER_LABELS[c]} (n={len(grp)})",
            edgecolors="none",
        )

    # Reference line: ATM IV = VIX (term structure par)
    lim = max(df["vix"].max(), df["atm_iv"].max()) + 2
    ax.plot([0, lim], [0, lim], "k--", linewidth=0.8, alpha=0.4, label="ATM IV = VIX")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("VIX")
    ax.set_ylabel("0DTE ATM IV (%)")
    ax.set_title("VIX vs 0DTE ATM IV by Cluster")
    ax.legend(framealpha=0.9)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "vix_vs_atm_iv.png", dpi=150)
    plt.close(fig)
    print("  saved vix_vs_atm_iv.png")


# ---------------------------------------------------------------------------
# 6. dist_to_zgl KDE by cluster
# ---------------------------------------------------------------------------
def plot_dist_to_zgl_kde(df: pd.DataFrame) -> None:
    from scipy.stats import gaussian_kde

    fig, ax = plt.subplots(figsize=(9, 5))
    x_range = np.linspace(df["dist_to_zgl"].quantile(0.01), df["dist_to_zgl"].quantile(0.99), 300)

    for c, grp in df.groupby("cluster"):
        vals = grp["dist_to_zgl"].dropna().values
        if len(vals) < 10:
            continue
        kde = gaussian_kde(vals, bw_method=0.3)
        ax.plot(x_range, kde(x_range), color=CLUSTER_COLORS[c],
                linewidth=2, label=f"{CLUSTER_LABELS[c]} (n={len(grp)})")
        ax.fill_between(x_range, kde(x_range), alpha=0.12, color=CLUSTER_COLORS[c])

    ax.axvline(0, color="black", linewidth=1, linestyle="--", alpha=0.5, label="ZGL = Spot")
    ax.set_xlabel("Spot − Zero Gamma Level (pts)  [+ = spot above ZGL]")
    ax.set_ylabel("Density")
    ax.set_title("Distance from Spot to Zero Gamma Level by Cluster")
    ax.legend(framealpha=0.9)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "dist_to_zgl_kde.png", dpi=150)
    plt.close(fig)
    print("  saved dist_to_zgl_kde.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    print("Loading and clustering...")
    df = load_and_cluster()
    print(f"  {len(df)} rows, {df['cluster'].nunique()} clusters\n")

    print("Generating plots...")
    plot_scatter_dist_vs_gex(df)
    plot_dist_by_hour(df)
    plot_cluster_by_month(df)
    plot_gex_profile(df)
    plot_vix_vs_atm_iv(df)
    plot_dist_to_zgl_kde(df)

    print(f"\nAll plots saved → {OUT_DIR}/")


if __name__ == "__main__":
    main()
