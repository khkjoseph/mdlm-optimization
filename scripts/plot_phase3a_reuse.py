from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


INPUT = Path(
    "experiments/phase3a_reuse/"
    "metrics/reuse_runs.csv"
)

SUMMARY = Path(
    "experiments/phase3a_reuse/"
    "metrics/reuse_summary.csv"
)

OUTPUT_DIR = Path(
    "experiments/phase3a_reuse/plots"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


df = pd.read_csv(INPUT)

df = df[
    (
        df["status"] == "completed"
    )
    &
    (
        df["gen_ppl_valid"]
        .astype(str)
        .str.lower()
        == "true"
    )
].copy()


df["gen_ppl"] = pd.to_numeric(
    df["gen_ppl"],
    errors="coerce",
)

df["reuse_fraction"] = pd.to_numeric(
    df["reuse_fraction"],
    errors="coerce",
)


# =========================================================
# Paired baseline Gen-PPL
# =========================================================

dense = (
    df[
        df["method"] == "dense"
    ][
        [
            "steps",
            "seed",
            "gen_ppl",
        ]
    ]
    .rename(
        columns={
            "gen_ppl":
                "dense_gen_ppl"
        }
    )
)


df = df.merge(
    dense,
    on=[
        "steps",
        "seed",
    ],
    how="left",
)


df["delta_gen_ppl"] = (
    df["gen_ppl"]
    - df["dense_gen_ppl"]
)


# =========================================================
# Aggregate
# =========================================================

summary = (
    df.groupby(
        [
            "steps",
            "method",
            "n_layers",
            "refresh_interval",
        ],
        as_index=False,
    )
    .agg(
        n_runs=(
            "run_id",
            "count",
        ),

        mean_gen_ppl=(
            "gen_ppl",
            "mean",
        ),

        std_gen_ppl=(
            "gen_ppl",
            "std",
        ),

        mean_delta_gen_ppl=(
            "delta_gen_ppl",
            "mean",
        ),

        std_delta_gen_ppl=(
            "delta_gen_ppl",
            "std",
        ),

        mean_reuse_fraction=(
            "reuse_fraction",
            "mean",
        ),
    )
)


summary.to_csv(
    SUMMARY,
    index=False,
)


print(
    "\n===== PHASE 3 SUMMARY =====\n"
)

print(
    summary.to_string(
        index=False
    )
)


# =========================================================
# Main research graph
#
# x = stale-representation reuse proxy
# y = generation-quality penalty
# =========================================================

for steps in sorted(
    summary["steps"].unique()
):

    x = summary[
        summary["steps"] == steps
    ].copy()

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    ax.scatter(
        x["mean_reuse_fraction"],
        x["mean_delta_gen_ppl"],
    )

    ax.axhline(
        0,
        linewidth=1,
    )

    for _, row in x.iterrows():

        ax.annotate(
            row["method"],
            (
                row["mean_reuse_fraction"],
                row["mean_delta_gen_ppl"],
            ),
            xytext=(5, 5),
            textcoords="offset points",
        )

    ax.set_xlabel(
        "Stale layer-token reuse fraction "
        "(proxy, not measured compute reduction)"
    )

    ax.set_ylabel(
        "Δ Generative PPL vs dense DDPM"
    )

    ax.set_title(
        "Quality Sensitivity to "
        f"Representation Reuse ({steps} steps)"
    )

    ax.grid(
        alpha=0.25
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR
        / f"reuse_vs_quality_s{steps}.png",
        dpi=250,
    )

    plt.close(fig)


print()
print(f"Saved summary: {SUMMARY}")
print(f"Saved plots: {OUTPUT_DIR}")

