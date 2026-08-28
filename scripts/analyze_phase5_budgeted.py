from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(
    "experiments/"
    "phase5_budgeted"
)

INPUT = (
    ROOT
    / "metrics"
    / "phase5_runs.csv"
)

SUMMARY = (
    ROOT
    / "metrics"
    / "phase5_summary.csv"
)

PLOTS = (
    ROOT
    / "plots"
)

PLOTS.mkdir(
    parents=True,
    exist_ok=True,
)


df = pd.read_csv(
    INPUT
)


df = df[
    df["status"]
    == "completed"
].copy()


numeric = [
    "gen_ppl",
    "seconds_per_sequence",
    "mean_active_fraction",
    "actual_optional_refresh_fraction",
    "transformer_compute_reduction",
    "total_compute_reduction",
]

for column in numeric:

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce",
    )


# =========================================================
# Pair quality against Phase-5 dense implementation.
#
# This avoids the stock-vs-rewritten-kernel numerical
# mismatch we discovered in Phase 4.
# =========================================================

dense = (
    df[
        df["method"]
        == "dense"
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
    - df[
        "dense_gen_ppl"
    ]
)


df[
    "abs_delta_gen_ppl"
] = (
    df[
        "delta_gen_ppl"
    ].abs()
)


summary = (
    df.groupby(
        [
            "steps",
            "method",
            "budget",
        ],
        as_index=False,
    )
    .agg(
        n_runs=(
            "seed",
            "nunique",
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

        mean_seconds=(
            "seconds_per_sequence",
            "mean",
        ),

        mean_active_fraction=(
            "mean_active_fraction",
            "mean",
        ),

        mean_optional_refresh=(
            "actual_optional_refresh_fraction",
            "mean",
        ),

        mean_transformer_reduction=(
            "transformer_compute_reduction",
            "mean",
        ),

        mean_total_reduction=(
            "total_compute_reduction",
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
    "===== PHASE 5 SUMMARY ====="
)
print()

print(
    summary.to_string(
        index=False
    )
)


# =========================================================
# Equal-budget comparison
# =========================================================

print()
print(
    "===== EQUAL-BUDGET TEST ====="
)
print()


for budget in [
    0.50,
    0.25,
]:

    u = summary[
        summary["method"]
        == (
            f"uniform_b"
            f"{int(budget*100)}"
        )
    ]

    s = summary[
        summary["method"]
        == (
            f"sensitivity_b"
            f"{int(budget*100)}"
        )
    ]

    if (
        len(u) == 1
        and len(s) == 1
    ):

        u_quality = float(
            u.iloc[0][
                "mean_abs_delta_gen_ppl"
            ]
        )

        s_quality = float(
            s.iloc[0][
                "mean_abs_delta_gen_ppl"
            ]
        )

        print(
            f"Budget {budget:.0%}"
        )

        print(
            "  Uniform |ΔPPL|:",
            u_quality
        )

        print(
            "  Sensitivity |ΔPPL|:",
            s_quality
        )

        print(
            "  Sensitivity advantage:",
            u_quality
            - s_quality
        )


# =========================================================
# Main presentation plot
# =========================================================

plot = summary[
    summary["method"]
    != "dense"
].copy()


fig, ax = plt.subplots(
    figsize=(8, 5)
)


ax.scatter(
    100
    * plot[
        "mean_transformer_reduction"
    ],
    plot[
        "mean_abs_delta_gen_ppl"
    ],
)


for _, row in (
    plot.iterrows()
):

    ax.annotate(
        row["method"],
        (
            100
            * row[
                "mean_transformer_reduction"
            ],

            row[
                "mean_abs_delta_gen_ppl"
            ],
        ),

        xytext=(
            5,
            5,
        ),

        textcoords=(
            "offset points"
        ),
    )


ax.set_xlabel(
    "Transformer compute reduction (%)"
)

ax.set_ylabel(
    "Mean |Δ Generative PPL|"
)

ax.set_title(
    "Phase 5: "
    "Where Should the Recomputation Budget Go?"
)

ax.grid(
    alpha=0.25
)


fig.tight_layout()


fig.savefig(
    PLOTS
    / "quality_vs_compute.png",
    dpi=250,
)


plt.close(fig)


print()
print(
    "Saved:",
    SUMMARY
)
