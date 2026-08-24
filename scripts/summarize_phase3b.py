from pathlib import Path

import pandas as pd


INPUT = Path(
    "experiments/phase3b_kv_reuse/"
    "metrics/phase3b_runs.csv"
)

OUTPUT = Path(
    "experiments/phase3b_kv_reuse/"
    "metrics/phase3b_summary.csv"
)


df = pd.read_csv(INPUT)

df = df[
    (df["status"] == "completed")
    &
    (
        df["gen_ppl_valid"]
        .astype(str)
        .str.lower()
        == "true"
    )
].copy()


for col in [
    "gen_ppl",
    "reuse_fraction_total",
    "reuse_fraction_window",
    "reuse_fraction_eligible",
    "mean_cache_age_steps",
]:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce",
    )


# =========================================================
# Paired dense baseline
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

        mean_reuse_fraction_total=(
            "reuse_fraction_total",
            "mean",
        ),

        mean_reuse_fraction_window=(
            "reuse_fraction_window",
            "mean",
        ),

        mean_cache_age_steps=(
            "mean_cache_age_steps",
            "mean",
        ),

        mean_reused_positions=(
            "reused_token_positions",
            "mean",
        ),
    )
)


summary.to_csv(
    OUTPUT,
    index=False,
)


print()
print(
    "===== PHASE 3B SUMMARY ====="
)
print()

print(
    summary.to_string(
        index=False
    )
)

print()
print(
    "Saved:",
    OUTPUT,
)
