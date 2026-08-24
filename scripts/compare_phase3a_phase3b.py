from pathlib import Path

import pandas as pd


P3A = Path(
    "experiments/phase3a_reuse/"
    "metrics/reuse_runs.csv"
)

P3B = Path(
    "experiments/phase3b_kv_reuse/"
    "metrics/phase3b_runs.csv"
)

OUT_DIR = Path(
    "experiments/phase3ab_comparison/"
    "metrics"
)

OUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

OUT = (
    OUT_DIR
    / "phase3a_vs_phase3b.csv"
)


def normalize_valid(df):

    return (
        df["gen_ppl_valid"]
        .astype(str)
        .str.lower()
        == "true"
    )


frames = []


# =========================================================
# Phase 3A
# =========================================================

if P3A.exists():

    a = pd.read_csv(P3A)

    a = a[
        (a["status"] == "completed")
        &
        normalize_valid(a)
    ].copy()

    a["phase"] = (
        "3A_hidden_reuse"
    )

    a["common_reuse_fraction"] = (
        pd.to_numeric(
            a["reuse_fraction"],
            errors="coerce",
        )
    )

    frames.append(a)


# =========================================================
# Phase 3B
# =========================================================

if P3B.exists():

    b = pd.read_csv(P3B)

    b = b[
        (b["status"] == "completed")
        &
        normalize_valid(b)
    ].copy()

    b["phase"] = (
        "3B_KV_reuse"
    )

    b["common_reuse_fraction"] = (
        pd.to_numeric(
            b["reuse_fraction_total"],
            errors="coerce",
        )
    )

    frames.append(b)


if not frames:
    raise RuntimeError(
        "No valid Phase 3A/3B results found."
    )


df = pd.concat(
    frames,
    ignore_index=True,
    sort=False,
)

df["gen_ppl"] = pd.to_numeric(
    df["gen_ppl"],
    errors="coerce",
)


# =========================================================
# Compute paired dense baseline separately per phase.
# =========================================================

dense = (
    df[
        df["method"] == "dense"
    ][
        [
            "phase",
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
        "phase",
        "steps",
        "seed",
    ],
    how="left",
)


df["delta_gen_ppl"] = (
    df["gen_ppl"]
    - df["dense_gen_ppl"]
)


comparison = (
    df.groupby(
        [
            "phase",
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

        std_delta_gen_ppl=(
            "delta_gen_ppl",
            "std",
        ),

        mean_reuse_fraction=(
            "common_reuse_fraction",
            "mean",
        ),
    )
)


comparison.to_csv(
    OUT,
    index=False,
)


print()
print(
    "===== PHASE 3A vs 3B ====="
)
print()

print(
    comparison.to_string(
        index=False
    )
)

print()
print(
    "Saved:",
    OUT,
)
