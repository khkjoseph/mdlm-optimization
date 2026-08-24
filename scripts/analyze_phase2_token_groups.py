from pathlib import Path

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


# ---------------------------------------------------------
# Load 100-step runs
# ---------------------------------------------------------

frames = []

for path in sorted(
    INPUT_DIR.glob(
        "ddpm_s100_seed*_rep.csv"
    )
):

    df = pd.read_csv(path)

    seed = int(
        path.stem
        .split("_seed")[1]
        .split("_")[0]
    )

    df["seed"] = seed

    frames.append(df)


df = pd.concat(
    frames,
    ignore_index=True
)


# ---------------------------------------------------------
# Keep meaningful groups
# ---------------------------------------------------------

groups = [
    "newly_unmasked",
    "previously_unmasked",
    "still_masked",
]

x = df[
    df["token_group"].isin(groups)
    &
    (df["n_tokens"] > 0)
].copy()


# ---------------------------------------------------------
# Aggregate per seed first
# ---------------------------------------------------------

per_seed = (
    x.groupby(
        ["seed", "token_group"],
        as_index=False
    )
    .agg(
        k_drift=("k_drift", "mean"),
        v_drift=("v_drift", "mean"),
        h_drift=("h_drift", "mean"),
    )
)


summary = (
    per_seed.groupby(
        "token_group"
    )
    .agg(
        K=("k_drift", "mean"),
        K_std=("k_drift", "std"),

        V=("v_drift", "mean"),
        V_std=("v_drift", "std"),

        H=("h_drift", "mean"),
        H_std=("h_drift", "std"),

        seeds=("seed", "nunique"),
    )
)


print(
    "\n=== TOKEN GROUP DRIFT ===\n"
)

print(
    summary.to_string()
)


summary.to_csv(
    INPUT_DIR
    / "phase2_token_group_summary.csv"
)


# ---------------------------------------------------------
# Plot
# ---------------------------------------------------------

plot_df = summary.reset_index()

fig, ax = plt.subplots(
    figsize=(8, 5)
)

ax.plot(
    plot_df["token_group"],
    plot_df["K"],
    marker="o",
    label="K"
)

ax.plot(
    plot_df["token_group"],
    plot_df["V"],
    marker="o",
    label="V"
)

ax.plot(
    plot_df["token_group"],
    plot_df["H"],
    marker="o",
    label="Hidden"
)

ax.set_xlabel(
    "Token state"
)

ax.set_ylabel(
    "Mean cosine drift"
)

ax.set_title(
    "Representation Change by Token State"
)

ax.grid(
    alpha=0.25
)

ax.legend()

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR
    / "token_group_drift.png",
    dpi=250
)

plt.close(fig)
