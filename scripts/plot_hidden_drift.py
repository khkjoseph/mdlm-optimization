import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

INPUT = Path(
    "experiments/phase2_drift/metrics/"
    "ddpm_s25_seed1_hidden.csv"
)

OUTPUT = Path(
    "experiments/phase2_drift/plots/"
    "hidden_drift_by_layer.png"
)

df = pd.read_csv(INPUT)

df = df[
    df["token_group"]
    == "previously_unmasked"
].copy()

summary = (
    df.groupby(
        "layer",
        as_index=False
    )
    ["h_drift"]
    .mean()
)

fig, ax = plt.subplots(
    figsize=(7, 5)
)

ax.plot(
    summary["layer"],
    summary["h_drift"],
    marker="o",
)

ax.set_xlabel(
    "Transformer layer"
)

ax.set_ylabel(
    "Mean cosine drift"
)

ax.set_title(
    "Hidden-State Drift of Previously Unmasked Tokens"
)

ax.set_xticks(
    summary["layer"]
)

ax.grid(
    alpha=0.25
)

fig.tight_layout()

OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True
)

fig.savefig(
    OUTPUT,
    dpi=250,
)

plt.close(fig)

print(
    f"Saved: {OUTPUT}"
)
