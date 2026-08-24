import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


INPUT_DIR = Path(
    "experiments/phase2_drift/metrics"
)

OUTPUT_DIR = Path(
    "experiments/phase2_drift/plots"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def parse_name(path):

    match = re.search(
        r"ddpm_s(\d+)_seed(\d+)_rep\.csv",
        path.name,
    )

    if not match:
        return None

    return {
        "steps": int(match.group(1)),
        "seed": int(match.group(2)),
    }


def weighted_mean(group, column):

    x = pd.to_numeric(
        group[column],
        errors="coerce",
    )

    w = pd.to_numeric(
        group["n_tokens"],
        errors="coerce",
    )

    valid = x.notna() & w.notna() & (w > 0)

    if not valid.any():
        return np.nan

    return np.average(
        x[valid],
        weights=w[valid],
    )


all_layer_summaries = []


paths = sorted(
    INPUT_DIR.glob("ddpm_s*_seed*_rep.csv")
)

if not paths:
    raise RuntimeError(
        f"No representation CSVs found in {INPUT_DIR}"
    )


for path in paths:

    meta = parse_name(path)

    if meta is None:
        continue

    steps = meta["steps"]
    seed = meta["seed"]

    print(
        f"Processing steps={steps}, seed={seed}"
    )

    df = pd.read_csv(path)


    # =====================================================
    # FIGURE 1
    # How much of the token sequence changes?
    # =====================================================

    trajectory = (
        df[
            df["token_group"] == "all"
        ][
            [
                "step",
                "t",
                "changed_token_fraction",
                "mask_ratio",
            ]
        ]
        .drop_duplicates(subset=["step"])
        .sort_values("step")
    )

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    ax.plot(
        trajectory["step"],
        trajectory["changed_token_fraction"],
        marker=".",
        label="Changed token fraction",
    )

    ax.plot(
        trajectory["step"],
        trajectory["mask_ratio"],
        label="Remaining mask ratio",
    )

    ax.set_xlabel(
        "Denoising step"
    )

    ax.set_ylabel(
        "Fraction of sequence"
    )

    ax.set_title(
        f"Token-State Evolution "
        f"(DDPM, {steps} steps, seed {seed})"
    )

    ax.set_ylim(
        bottom=0
    )

    ax.grid(
        alpha=0.25
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR
        / f"state_evolution_s{steps}_seed{seed}.png",
        dpi=250,
    )

    plt.close(fig)


    # =====================================================
    # Research case:
    #
    # token itself remained unmasked,
    # but something else in sequence changed.
    # =====================================================

    research = df[
        (
            df["token_group"]
            == "previously_unmasked"
        )
        &
        (
            df["changed_token_fraction"] > 0
        )
        &
        (
            df["n_tokens"] > 0
        )
    ].copy()


    # =====================================================
    # FIGURES 2-4
    # K/V/H heatmaps
    # =====================================================

    for metric in [
        "k_drift",
        "v_drift",
        "h_drift",
    ]:

        pivot = research.pivot_table(
            index="layer",
            columns="step",
            values=metric,
            aggfunc="mean",
        )

        pivot = pivot.sort_index()

        if pivot.empty:
            print(
                f"No data for {metric} "
                f"in {path.name}"
            )
            continue

        fig, ax = plt.subplots(
            figsize=(10, 5)
        )

        image = ax.imshow(
            pivot.values,
            aspect="auto",
            origin="lower",
            interpolation="nearest",
        )

        ax.set_xlabel(
            "Denoising step"
        )

        ax.set_ylabel(
            "Transformer layer"
        )

        ax.set_title(
            f"{metric}: Previously Unmasked Tokens\n"
            f"DDPM, {steps} steps, seed {seed}"
        )

        # Y labels
        ax.set_yticks(
            np.arange(len(pivot.index))
        )

        ax.set_yticklabels(
            pivot.index
        )

        # Avoid 100/500 unreadable x labels
        ncols = len(pivot.columns)

        n_ticks = min(
            10,
            ncols,
        )

        tick_indices = np.linspace(
            0,
            ncols - 1,
            n_ticks,
            dtype=int,
        )

        ax.set_xticks(
            tick_indices
        )

        ax.set_xticklabels(
            [
                pivot.columns[i]
                for i in tick_indices
            ]
        )

        cbar = fig.colorbar(
            image,
            ax=ax,
        )

        cbar.set_label(
            "Cosine distance"
        )

        fig.tight_layout()

        fig.savefig(
            OUTPUT_DIR
            / (
                f"{metric}_heatmap_"
                f"s{steps}_seed{seed}.png"
            ),
            dpi=250,
        )

        plt.close(fig)


    # =====================================================
    # FIGURE 5
    # Mean drift by layer
    # =====================================================

    rows = []

    for layer, group in research.groupby(
        "layer"
    ):

        row = {
            "steps": steps,
            "seed": seed,
            "layer": layer,

            "mean_k_drift":
                weighted_mean(
                    group,
                    "k_drift",
                ),

            "mean_v_drift":
                weighted_mean(
                    group,
                    "v_drift",
                ),

            "mean_h_drift":
                weighted_mean(
                    group,
                    "h_drift",
                ),
        }

        rows.append(row)
        all_layer_summaries.append(row)

    summary = pd.DataFrame(rows)

    if not summary.empty:

        fig, ax = plt.subplots(
            figsize=(8, 5)
        )

        ax.plot(
            summary["layer"],
            summary["mean_k_drift"],
            marker="o",
            label="K",
        )

        ax.plot(
            summary["layer"],
            summary["mean_v_drift"],
            marker="o",
            label="V",
        )

        ax.plot(
            summary["layer"],
            summary["mean_h_drift"],
            marker="o",
            label="Hidden",
        )

        ax.set_xlabel(
            "Transformer layer"
        )

        ax.set_ylabel(
            "Mean cosine drift"
        )

        ax.set_title(
            "Representation Drift after "
            "Partial Sequence Changes\n"
            f"DDPM, {steps} steps, seed {seed}"
        )

        ax.set_xticks(
            summary["layer"]
        )

        ax.grid(
            alpha=0.25
        )

        ax.legend()

        fig.tight_layout()

        fig.savefig(
            OUTPUT_DIR
            / (
                f"drift_by_layer_"
                f"s{steps}_seed{seed}.png"
            ),
            dpi=250,
        )

        plt.close(fig)


# =========================================================
# Combined numeric summary
# =========================================================

combined = pd.DataFrame(
    all_layer_summaries
)

combined.to_csv(
    INPUT_DIR
    / "phase2_layer_summary.csv",
    index=False,
)


# =========================================================
# Combined multi-seed plot
# =========================================================

if not combined.empty:

    aggregated = (
        combined
        .groupby(
            ["steps", "layer"],
            as_index=False,
        )
        .agg(
            mean_k_drift=(
                "mean_k_drift",
                "mean",
            ),
            mean_v_drift=(
                "mean_v_drift",
                "mean",
            ),
            mean_h_drift=(
                "mean_h_drift",
                "mean",
            ),
            n_seeds=(
                "seed",
                "nunique",
            ),
        )
    )

    for steps in sorted(
        aggregated["steps"].unique()
    ):

        x = aggregated[
            aggregated["steps"] == steps
        ]

        fig, ax = plt.subplots(
            figsize=(8, 5)
        )

        ax.plot(
            x["layer"],
            x["mean_k_drift"],
            marker="o",
            label="K",
        )

        ax.plot(
            x["layer"],
            x["mean_v_drift"],
            marker="o",
            label="V",
        )

        ax.plot(
            x["layer"],
            x["mean_h_drift"],
            marker="o",
            label="Hidden",
        )

        ax.set_xlabel(
            "Transformer layer"
        )

        ax.set_ylabel(
            "Mean cosine drift"
        )

        ax.set_title(
            f"Mean Representation Drift "
            f"({steps} DDPM steps)"
        )

        ax.set_xticks(
            x["layer"]
        )

        ax.grid(
            alpha=0.25
        )

        ax.legend()

        fig.tight_layout()

        fig.savefig(
            OUTPUT_DIR
            / f"mean_drift_by_layer_s{steps}.png",
            dpi=250,
        )

        plt.close(fig)


print()
print("Phase 2 visualization complete.")
print(
    f"Summary: "
    f"{INPUT_DIR / 'phase2_layer_summary.csv'}"
)
print(
    f"Plots: {OUTPUT_DIR}"
)
