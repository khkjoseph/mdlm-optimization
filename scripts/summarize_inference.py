import pandas as pd
from pathlib import Path

INPUT = Path(
    "experiments/phase1_baseline/metrics/inference.csv"
)

OUTPUT = Path(
    "experiments/phase1_baseline/metrics/results.csv"
)


# ---------------------------------------------------------
# 1. Load raw runs
# ---------------------------------------------------------

if not INPUT.exists():
    raise FileNotFoundError(
        f"Cannot find inference data:\n{INPUT}"
    )

df = pd.read_csv(INPUT)

print(f"Total rows in inference.csv: {len(df)}")


# ---------------------------------------------------------
# 2. Keep only successful runs
# ---------------------------------------------------------

df = df[
    (df["status"] == "completed")
    & (df["return_code"] == 0)
].copy()

print(f"Successful runs: {len(df)}")

if df.empty:
    raise RuntimeError(
        "No successful inference runs found."
    )


# ---------------------------------------------------------
# 3. Convert numeric columns
# ---------------------------------------------------------

numeric_columns = [
    "steps",
    "seq_length",
    "batch_size",
    "num_sample_batches",
    "sample_time_total_sec",
    "sample_time_mean_batch_sec",
    "seconds_per_sequence",
    "tokens_per_second",
    "peak_gpu_mb",
    "gen_ppl",
]

for col in numeric_columns:
    if col in df.columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )


# ---------------------------------------------------------
# 4. Clean generative PPL
# ---------------------------------------------------------

# CSV may contain True/False as strings.
df["gen_ppl_valid"] = (
    df["gen_ppl_valid"]
    .astype(str)
    .str.lower()
    .map({
        "true": True,
        "false": False,
    })
    .fillna(False)
)

# Never use invalid Gen-PPL values in means.
df.loc[
    ~df["gen_ppl_valid"],
    "gen_ppl"
] = float("nan")


# ---------------------------------------------------------
# 5. Aggregate runs
# ---------------------------------------------------------

GROUP_COLUMNS = [
    "model",
    "sampler",
    "steps",
    "seq_length",
    "batch_size",
    "num_sample_batches",
]

results = (
    df
    .groupby(
        GROUP_COLUMNS,
        as_index=False,
        dropna=False,
    )
    .agg(
        # Number of successful runs
        n_runs=(
            "run_id",
            "count"
        ),

        # Runtime statistics
        mean_seconds_per_sequence=(
            "seconds_per_sequence",
            "mean"
        ),
        median_seconds_per_sequence=(
            "seconds_per_sequence",
            "median"
        ),
        std_seconds_per_sequence=(
            "seconds_per_sequence",
            "std"
        ),
        min_seconds_per_sequence=(
            "seconds_per_sequence",
            "min"
        ),
        max_seconds_per_sequence=(
            "seconds_per_sequence",
            "max"
        ),

        # Throughput
        mean_tokens_per_second=(
            "tokens_per_second",
            "mean"
        ),
        std_tokens_per_second=(
            "tokens_per_second",
            "std"
        ),

        # Memory
        mean_peak_gpu_mb=(
            "peak_gpu_mb",
            "mean"
        ),

        # Generative quality
        mean_gen_ppl=(
            "gen_ppl",
            "mean"
        ),
        median_gen_ppl=(
            "gen_ppl",
            "median"
        ),
        std_gen_ppl=(
            "gen_ppl",
            "std"
        ),

        # Number of usable Gen-PPL runs
        valid_gen_ppl_runs=(
            "gen_ppl_valid",
            "sum"
        ),
    )
)


# ---------------------------------------------------------
# 6. Sort logically
# ---------------------------------------------------------

results = results.sort_values(
    by=["sampler", "steps"]
)


# ---------------------------------------------------------
# 7. Save results.csv
# ---------------------------------------------------------

OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True
)

results.to_csv(
    OUTPUT,
    index=False
)


# ---------------------------------------------------------
# 8. Print clean summary
# ---------------------------------------------------------

display_columns = [
    "sampler",
    "steps",
    "n_runs",
    "mean_seconds_per_sequence",
    "std_seconds_per_sequence",
    "mean_tokens_per_second",
    "mean_gen_ppl",
    "std_gen_ppl",
    "valid_gen_ppl_runs",
]

print("\n===== INFERENCE SUMMARY =====\n")

print(
    results[display_columns]
    .to_string(index=False)
)

print(
    f"\nSaved:\n{OUTPUT}"
)