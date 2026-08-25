from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(
    "experiments/"
    "phase4b_ablation"
)

INPUT = (
    ROOT
    / "metrics"
    / "phase4b_runs.csv"
)

SUMMARY = (
    ROOT
    / "metrics"
    / "phase4b_summary.csv"
)

PLOTS = (
    ROOT
    / "plots"
)

PLOTS.mkdir(
    parents=True,
    exist_ok=True,
)


df = pd.read_csv(INPUT)

df = df[
    df["status"]
    == "completed"
].copy()


numeric = [
    "gen_ppl",
    "seconds_per_sequence",
    "tokens_per_second",
    "peak_gpu_mb",
    "mean_active_fraction",
    "estimated_compute_ratio",
    "estimated_compute_reduction",
]

for col in numeric:

    df[col] = pd.to_numeric(
        df[col],
        errors="coerce",
    )


# =========================================================
# Pair everything with stock DDPM by seed
# =========================================================

dense = (
    df[
        df["method"]
        == "original_dense"
    ][
        [
            "steps",
            "seed",
            "gen_ppl",
            "seconds_per_sequence",
        ]
    ]
    .rename(
        columns={
            "gen_ppl":
                "dense_gen_ppl",

            "seconds_per_sequence":
                "dense_seconds",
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


df["abs_delta_gen_ppl"] = (
    df["delta_gen_ppl"]
    .abs()
)


df["speedup_vs_dense"] = (
    df["dense_seconds"]
    / df[
        "seconds_per_sequence"
    ]
)


df["runtime_reduction_pct"] = (
    100
    * (
        1
        -
        df[
            "seconds_per_sequence"
        ]
        / df["dense_seconds"]
    )
)


# =========================================================
# Aggregate
# =========================================================

summary = (
    df.groupby(
        [
            "steps",
            "method",
        ],
        as_index=False,
    )
    .agg(
        n_runs=(
            "seed",
            "count",
        ),

        mean_gen_ppl=(
            "gen_ppl",
            "mean",
        ),

        mean_delta_gen_ppl=(
            "delta_gen_ppl",
            "mean",
        ),

        mean_abs_delta_gen_ppl=(
            "abs_delta_gen_ppl",
            "mean",
        ),

        std_delta_gen_ppl=(
            "delta_gen_ppl",
            "std",
        ),

        mean_seconds=(
            "seconds_per_sequence",
            "mean",
        ),

        std_seconds=(
            "seconds_per_sequence",
            "std",
        ),

        mean_speedup=(
            "speedup_vs_dense",
            "mean",
        ),

        mean_runtime_reduction_pct=(
            "runtime_reduction_pct",
            "mean",
        ),

        mean_active_fraction=(
            "mean_active_fraction",
            "mean",
        ),

        mean_compute_reduction=(
            "estimated_compute_reduction",
            "mean",
        ),
    )
)


summary.to_csv(
    SUMMARY,
    index=False,
)


print()
print(
    "===== PHASE 4B ====="
)
print()

print(
    summary.to_string(
        index=False
    )
)


# =========================================================
# Correctness control
# =========================================================

control = df[
    df["method"]
    == "phase4_dense"
]

print()
print(
    "===== DENSE CONTROL ====="
)
print()

print(
    control[
        [
            "seed",
            "delta_gen_ppl",
            "speedup_vs_dense",
        ]
    ].to_string(
        index=False
    )
)


# =========================================================
# Quality vs REAL speedup
# =========================================================

plot = summary[
    summary["method"]
    != "phase4_dense"
].copy()


fig, ax = plt.subplots(
    figsize=(8, 5)
)


ax.scatter(
    plot["mean_speedup"],
    plot[
        "mean_delta_gen_ppl"
    ],
)


for _, row in plot.iterrows():

    ax.annotate(
        row["method"],
        (
            row["mean_speedup"],
            row[
                "mean_delta_gen_ppl"
            ],
        ),
        xytext=(5, 5),
        textcoords="offset points",
    )


ax.axhline(
    0,
    linewidth=1,
)

ax.axvline(
    1,
    linewidth=1,
)


ax.set_xlabel(
    "Actual wall-clock speedup "
    "vs stock DDPM"
)

ax.set_ylabel(
    "Δ Generative PPL"
)

ax.set_title(
    "Phase 4B: "
    "Quality vs Actual Speedup"
)

ax.grid(
    alpha=0.25
)

fig.tight_layout()

fig.savefig(
    PLOTS
    / "quality_vs_speedup.png",
    dpi=250,
)

plt.close(fig)


# =========================================================
# Estimated compute vs measured runtime
# =========================================================

fig, ax = plt.subplots(
    figsize=(8, 5)
)

ax.scatter(
    100
    * plot[
        "mean_compute_reduction"
    ],
    plot[
        "mean_runtime_reduction_pct"
    ],
)


for _, row in plot.iterrows():

    ax.annotate(
        row["method"],
        (
            100
            * row[
                "mean_compute_reduction"
            ],
            row[
                "mean_runtime_reduction_pct"
            ],
        ),
        xytext=(5, 5),
        textcoords="offset points",
    )


ax.set_xlabel(
    "Estimated MAC reduction (%)"
)

ax.set_ylabel(
    "Measured runtime reduction (%)"
)

ax.set_title(
    "Do Arithmetic Savings "
    "Become GPU Speedup?"
)

ax.grid(
    alpha=0.25
)

fig.tight_layout()

fig.savefig(
    PLOTS
    / "compute_vs_runtime.png",
    dpi=250,
)

plt.close(fig)


print()
print(
    "Saved:",
    SUMMARY
)

