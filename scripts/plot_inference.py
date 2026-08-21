import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

INPUT = Path(
    "experiments/phase1_baseline/metrics/results.csv"
)

OUTPUT_DIR = Path(
    "experiments/phase1_baseline/plots"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ---------------------------------------------------------
# Load summarized results
# ---------------------------------------------------------

df = pd.read_csv(INPUT)

df = df.sort_values(
    ["sampler", "steps"]
)


# ---------------------------------------------------------
# Helper
# ---------------------------------------------------------

def has_valid_std(series):
    return (
        series.notna().any()
        and (series.fillna(0) != 0).any()
    )


# =========================================================
# FIGURE 1
# Sampling steps vs runtime
# =========================================================

fig, ax = plt.subplots(
    figsize=(7, 5)
)

for sampler, group in df.groupby("sampler"):

    group = group.sort_values("steps")

    if has_valid_std(
        group["std_seconds_per_sequence"]
    ):

        ax.errorbar(
            group["steps"],
            group["mean_seconds_per_sequence"],
            yerr=group[
                "std_seconds_per_sequence"
            ],
            marker="o",
            capsize=4,
            label=sampler,
        )

    else:

        ax.plot(
            group["steps"],
            group["mean_seconds_per_sequence"],
            marker="o",
            label=sampler,
        )

ax.set_xlabel(
    "Number of denoising steps"
)

ax.set_ylabel(
    "Seconds per sequence"
)

ax.set_title(
    "Inference Runtime vs Denoising Steps"
)

ax.grid(
    alpha=0.25
)

ax.legend()

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "runtime_vs_steps.png",
    dpi=250
)

plt.close(fig)


# =========================================================
# FIGURE 2
# Sampling steps vs throughput
# =========================================================

fig, ax = plt.subplots(
    figsize=(7, 5)
)

for sampler, group in df.groupby("sampler"):

    group = group.sort_values("steps")

    ax.plot(
        group["steps"],
        group["mean_tokens_per_second"],
        marker="o",
        label=sampler,
    )

ax.set_xlabel(
    "Number of denoising steps"
)

ax.set_ylabel(
    "Tokens per second"
)

ax.set_title(
    "Throughput vs Denoising Steps"
)

ax.grid(
    alpha=0.25
)

ax.legend()

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "throughput_vs_steps.png",
    dpi=250
)

plt.close(fig)


# =========================================================
# FIGURE 3
# Sampling steps vs generative PPL
# =========================================================

valid = df[
    df["valid_gen_ppl_runs"] > 0
].copy()

fig, ax = plt.subplots(
    figsize=(7, 5)
)

for sampler, group in valid.groupby("sampler"):

    group = group.sort_values("steps")

    if has_valid_std(
        group["std_gen_ppl"]
    ):

        ax.errorbar(
            group["steps"],
            group["mean_gen_ppl"],
            yerr=group["std_gen_ppl"],
            marker="o",
            capsize=4,
            label=sampler,
        )

    else:

        ax.plot(
            group["steps"],
            group["mean_gen_ppl"],
            marker="o",
            label=sampler,
        )

ax.set_xlabel(
    "Number of denoising steps"
)

ax.set_ylabel(
    "Generative perplexity"
)

ax.set_title(
    "Generation Quality vs Denoising Steps"
)

ax.grid(
    alpha=0.25
)

ax.legend()

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "gen_ppl_vs_steps.png",
    dpi=250
)

plt.close(fig)


# =========================================================
# FIGURE 4
# Quality–compute frontier
# =========================================================

fig, ax = plt.subplots(
    figsize=(7, 5)
)

for sampler, group in valid.groupby("sampler"):

    group = group.sort_values(
        "mean_seconds_per_sequence"
    )

    ax.plot(
        group["mean_seconds_per_sequence"],
        group["mean_gen_ppl"],
        marker="o",
        label=sampler,
    )

    # Label each point with number of steps
    for _, row in group.iterrows():

        ax.annotate(
            f'{int(row["steps"])}',
            (
                row[
                    "mean_seconds_per_sequence"
                ],
                row["mean_gen_ppl"],
            ),
            xytext=(5, 5),
            textcoords="offset points",
        )


ax.set_xlabel(
    "Seconds per generated sequence"
)

ax.set_ylabel(
    "Generative perplexity"
)

ax.set_title(
    "Quality–Compute Tradeoff"
)

ax.grid(
    alpha=0.25
)

ax.legend()

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "quality_vs_runtime.png",
    dpi=250
)

plt.close(fig)


print("Saved plots:")

for path in sorted(
    OUTPUT_DIR.glob("*.png")
):
    print(path)
