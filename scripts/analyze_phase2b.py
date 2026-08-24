from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


INPUT = Path(
    "experiments/phase2_drift/"
    "metrics/phase2b_sensitivity.csv"
)

OUTPUT_DIR = Path(
    "experiments/phase2_drift/plots"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


df = pd.read_csv(INPUT)

df = df.dropna(
    subset=[
        "h_drift",
        "output_kl",
        "delta_nll",
        "abs_delta_nll",
    ]
).copy()


# =========================================================
# 1. Correlation
# =========================================================

rho_kl = (
    df[
        ["h_drift", "output_kl"]
    ]
    .corr(method="spearman")
    .iloc[0, 1]
)

rho_abs_nll = (
    df[
        ["h_drift", "abs_delta_nll"]
    ]
    .corr(method="spearman")
    .iloc[0, 1]
)


print()
print("===== PHASE 2B CORRELATION =====")
print()

print(
    f"Spearman(H drift, Output KL) "
    f"= {rho_kl:.4f}"
)

print(
    f"Spearman(H drift, |ΔNLL|) "
    f"= {rho_abs_nll:.4f}"
)


# =========================================================
# 2. Drift quintiles
# =========================================================

labels = [
    "Q1 most stable",
    "Q2",
    "Q3",
    "Q4",
    "Q5 least stable",
]

# rank first prevents duplicate-value qcut problems
df["drift_group"] = pd.qcut(
    df["h_drift"].rank(
        method="first"
    ),
    q=5,
    labels=labels,
)


summary = (
    df.groupby(
        "drift_group",
        observed=True,
        as_index=False,
    )
    .agg(
        mean_h_drift=(
            "h_drift",
            "mean",
        ),

        mean_output_kl=(
            "output_kl",
            "mean",
        ),

        mean_delta_nll=(
            "delta_nll",
            "mean",
        ),

        mean_abs_delta_nll=(
            "abs_delta_nll",
            "mean",
        ),

        mean_delta_nll_pct=(
            "delta_nll_pct",
            "mean",
        ),

        top1_disagreement=(
            "top1_disagreement",
            "mean",
        ),

        observations=(
            "layer",
            "count",
        ),
    )
)


summary[
    "top1_disagreement_pct"
] = (
    summary["top1_disagreement"]
    * 100
)


print()
print("===== DRIFT QUINTILES =====")
print()

print(
    summary[
        [
            "drift_group",
            "mean_h_drift",
            "mean_output_kl",
            "mean_delta_nll",
            "mean_abs_delta_nll",
            "mean_delta_nll_pct",
            "top1_disagreement_pct",
            "observations",
        ]
    ].to_string(
        index=False
    )
)


summary.to_csv(
    "experiments/phase2_drift/"
    "metrics/phase2b_quantiles.csv",
    index=False,
)


# =========================================================
# 3. Denoising-stage summary
# =========================================================

stage_order = [
    "early",
    "mid_early",
    "mid_late",
    "late",
]

stage_summary = (
    df.groupby(
        "stage",
        as_index=False,
    )
    .agg(
        h_drift=("h_drift", "mean"),
        output_kl=("output_kl", "mean"),
        delta_nll=("delta_nll", "mean"),
        abs_delta_nll=(
            "abs_delta_nll",
            "mean",
        ),
        top1_disagreement=(
            "top1_disagreement",
            "mean",
        ),
    )
)

stage_summary["stage"] = pd.Categorical(
    stage_summary["stage"],
    categories=stage_order,
    ordered=True,
)

stage_summary = (
    stage_summary.sort_values(
        "stage"
    )
)


print()
print("===== DENOISING STAGE =====")
print()

print(
    stage_summary.to_string(
        index=False
    )
)


stage_summary.to_csv(
    "experiments/phase2_drift/"
    "metrics/phase2b_stage_summary.csv",
    index=False,
)


# =========================================================
# 4. Scatter:
# H drift -> KL
# =========================================================

plot_df = df[
    (df["h_drift"] > 0)
    &
    (df["output_kl"] > 0)
].copy()


fig, ax = plt.subplots(
    figsize=(7, 5)
)

ax.scatter(
    plot_df["h_drift"],
    plot_df["output_kl"],
    alpha=0.6,
)

ax.set_xscale("log")
ax.set_yscale("log")

ax.set_xlabel(
    "Hidden-state drift"
)

ax.set_ylabel(
    "Output KL divergence"
)

ax.set_title(
    "Does Internal Change Predict "
    "Functional Sensitivity?"
)

ax.text(
    0.05,
    0.95,
    f"Spearman ρ = {rho_kl:.3f}",
    transform=ax.transAxes,
    va="top",
)

ax.grid(
    alpha=0.25
)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR
    / "phase2b_h_drift_vs_kl.png",
    dpi=250,
)

plt.close(fig)


# =========================================================
# 5. Scatter:
# H drift -> absolute NLL effect
# =========================================================

plot_df = df[
    (df["h_drift"] > 0)
    &
    (df["abs_delta_nll"] > 0)
].copy()


fig, ax = plt.subplots(
    figsize=(7, 5)
)

ax.scatter(
    plot_df["h_drift"],
    plot_df["abs_delta_nll"],
    alpha=0.6,
)

ax.set_xscale("log")
ax.set_yscale("log")

ax.set_xlabel(
    "Hidden-state drift"
)

ax.set_ylabel(
    "|ΔNLL|"
)

ax.set_title(
    "Representation Drift vs "
    "Prediction Sensitivity"
)

ax.text(
    0.05,
    0.95,
    f"Spearman ρ = {rho_abs_nll:.3f}",
    transform=ax.transAxes,
    va="top",
)

ax.grid(
    alpha=0.25
)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR
    / "phase2b_h_drift_vs_nll.png",
    dpi=250,
)

plt.close(fig)


print()
print(
    "Saved:"
)

print(
    "  phase2b_quantiles.csv"
)

print(
    "  phase2b_stage_summary.csv"
)

print(
    "  phase2b_h_drift_vs_kl.png"
)

print(
    "  phase2b_h_drift_vs_nll.png"
)
