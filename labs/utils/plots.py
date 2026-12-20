from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

CLASS_NAMES = {0: "normal", 1: "suspicious"}
CLASS_PALETTE = {
    "normal": "#2C6EAE",
    "suspicious": "#D94F3D",
}

_RC = {
    "figure.facecolor": "white",
    "axes.facecolor": "#FAFBFC",
    "axes.edgecolor": "#D0D5DD",
    "axes.labelcolor": "#344054",
    "text.color": "#344054",
    "xtick.color": "#667085",
    "ytick.color": "#667085",
    "grid.color": "#EAECF0",
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "font.size": 11,
    "axes.labelsize": 11,
    "legend.frameon": False,
    "figure.dpi": 120,
}


def apply_theme() -> None:
    sns.set_theme(context="notebook", style="whitegrid", rc=_RC)


def plot_feature_histograms(
    frame: pd.DataFrame,
    *,
    features: list[str] | None = None,
    bins: int = 40,
) -> plt.Figure:
    apply_theme()
    columns = (
        list(features)
        if features is not None
        else [c for c in frame.columns if c != "label"]
    )
    plot_df = frame.assign(_class=frame["label"].map(CLASS_NAMES))

    n = len(columns)
    ncols = 2 if n > 1 else 1
    nrows = (n + ncols - 1) // ncols
    fig, _axes = plt.subplots(
        nrows,
        ncols,
        figsize=(5.6 * ncols, 3.5 * nrows),
        constrained_layout=True,
    )
    axes = list(fig.axes)
    for ax, feature in zip(axes, columns):
        sns.histplot(
            data=plot_df,
            x=feature,
            hue="_class",
            hue_order=["normal", "suspicious"],
            palette=CLASS_PALETTE,
            ax=ax,
            bins=bins,
            stat="density",
            common_norm=False,
            element="step",
            fill=True,
            alpha=0.42,
            linewidth=1.4,
        )
        ax.set_xlabel(feature.replace("_", " "))
        ax.set_ylabel("density")
        legend = ax.get_legend()
        if legend is not None:
            legend.set_title("")
    for ax in axes[n:]:
        ax.remove()
    plt.close(fig)
    return fig
