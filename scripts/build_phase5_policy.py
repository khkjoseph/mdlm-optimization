import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


STAGES = [
    "early",
    "mid_early",
    "mid_late",
    "late",
]


def allocate_budget(
    scores,
    target_budget,
    min_fraction=0.05,
    max_fraction=1.0,
):
    """
    Allocate refresh fractions proportional to sensitivity
    while keeping the MEAN fraction close to target_budget.
    """

    scores = np.asarray(
        scores,
        dtype=float,
    )

    scores = np.maximum(
        scores,
        1e-8,
    )

    lo = 0.0
    hi = 1000.0

    for _ in range(100):

        scale = (
            lo + hi
        ) / 2.0

        fractions = np.clip(
            scale * scores,
            min_fraction,
            max_fraction,
        )

        if fractions.mean() > target_budget:
            hi = scale
        else:
            lo = scale

    return np.clip(
        ((lo + hi) / 2.0) * scores,
        min_fraction,
        max_fraction,
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        required=True,
    )

    parser.add_argument(
        "--budget",
        type=float,
        required=True,
    )

    parser.add_argument(
        "--output",
        required=True,
    )

    args = parser.parse_args()

    if not (
        0 < args.budget <= 1
    ):
        raise ValueError(
            "budget must be in (0, 1]"
        )

    df = pd.read_csv(
        args.input
    )

    required = {
        "stage",
        "layer",
        "output_kl",
        "abs_delta_nll",
    }

    missing = (
        required
        - set(df.columns)
    )

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )


    # =====================================================
    # Aggregate functional sensitivity
    # =====================================================

    x = (
        df.groupby(
            [
                "stage",
                "layer",
            ],
            as_index=False,
        )
        .agg(
            output_kl=(
                "output_kl",
                "mean",
            ),

            abs_delta_nll=(
                "abs_delta_nll",
                "mean",
            ),
        )
    )


    # =====================================================
    # Layer 11 caveat
    #
    # Phase 2B changed H AFTER block 11 attention.
    # Its apparent zero sensitivity is therefore an
    # intervention-location artifact.
    #
    # Use layer 10 as a conservative proxy.
    # =====================================================

    for stage in STAGES:

        source = x[
            (x["stage"] == stage)
            &
            (x["layer"] == 10)
        ]

        target = x[
            (x["stage"] == stage)
            &
            (x["layer"] == 11)
        ]

        if (
            len(source) == 1
            and len(target) == 1
        ):

            idx = target.index[0]

            x.loc[
                idx,
                "output_kl"
            ] = source.iloc[
                0
            ]["output_kl"]

            x.loc[
                idx,
                "abs_delta_nll"
            ] = source.iloc[
                0
            ]["abs_delta_nll"]


    # =====================================================
    # Combine two FUNCTIONAL metrics.
    #
    # Rank-normalization avoids comparing their raw scales.
    # Drift itself is intentionally NOT used here.
    # =====================================================

    x["kl_rank"] = (
        x["output_kl"]
        .rank(
            pct=True
        )
    )

    x["nll_rank"] = (
        x["abs_delta_nll"]
        .rank(
            pct=True
        )
    )

    x["sensitivity_score"] = (
        0.5 * x["kl_rank"]
        +
        0.5 * x["nll_rank"]
    )


    # =====================================================
    # Allocate SAME overall cell budget.
    #
    # More sensitive cells receive more refresh.
    # =====================================================

    fractions = allocate_budget(
        x["sensitivity_score"]
        .to_numpy(),

        target_budget=args.budget,
    )

    x[
        "refresh_fraction"
    ] = fractions


    policy = {
        "target_budget":
            args.budget,

        "signals": [
            "output_kl",
            "abs_delta_nll",
        ],

        "note":
            (
                "Offline Phase-2B functional "
                "sensitivity calibration. "
                "Layer 11 uses layer 10 proxy."
            ),

        "scores":
            {},

        "fractions":
            {},
    }


    for stage in STAGES:

        policy[
            "scores"
        ][stage] = {}

        policy[
            "fractions"
        ][stage] = {}


        stage_df = (
            x[
                x["stage"]
                == stage
            ]
            .sort_values(
                "layer"
            )
        )


        for _, row in (
            stage_df.iterrows()
        ):

            layer = str(
                int(row["layer"])
            )

            policy[
                "scores"
            ][stage][layer] = float(
                row[
                    "sensitivity_score"
                ]
            )

            policy[
                "fractions"
            ][stage][layer] = float(
                row[
                    "refresh_fraction"
                ]
            )


    output = Path(
        args.output
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(
        json.dumps(
            policy,
            indent=2,
        )
    )


    print()
    print(
        "===== PHASE 5 POLICY ====="
    )
    print()

    print(
        x[
            [
                "stage",
                "layer",
                "output_kl",
                "abs_delta_nll",
                "sensitivity_score",
                "refresh_fraction",
            ]
        ].to_string(
            index=False
        )
    )

    print()
    print(
        "Target budget:",
        args.budget
    )

    print(
        "Actual mean fraction:",
        x[
            "refresh_fraction"
        ].mean()
    )

    print(
        "Saved:",
        output
    )


if __name__ == "__main__":
    main()

