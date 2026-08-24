import argparse
import csv
import json
import os
import re
import subprocess
from datetime import datetime
from pathlib import Path

import pandas as pd


ROOT = Path.cwd()

OUTPUT_DIR = (
    ROOT
    / "experiments"
    / "phase3a_reuse"
)

METRICS_DIR = (
    OUTPUT_DIR / "metrics"
)

RAW_DIR = (
    OUTPUT_DIR / "raw"
)

METRICS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RAW_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CSV_PATH = (
    METRICS_DIR / "reuse_runs.csv"
)


FIELDS = [
    "run_id",
    "timestamp",
    "method",
    "steps",
    "seed",
    "layers",
    "n_layers",
    "refresh_interval",
    "gen_ppl",
    "gen_ppl_valid",
    "sample_time_total_sec",
    "reuse_fraction",
    "reused_layer_token_positions",
    "total_selected_layer_token_positions",
    "status",
    "return_code",
    "log_path",
]


def append_csv(row):

    exists = CSV_PATH.exists()

    with CSV_PATH.open(
        "a",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=FIELDS,
        )

        if not exists:
            writer.writeheader()

        writer.writerow(row)


def completed_keys():

    if not CSV_PATH.exists():
        return set()

    try:
        df = pd.read_csv(CSV_PATH)
    except Exception:
        return set()

    df = df[
        df["status"] == "completed"
    ]

    return set(
        zip(
            df["method"].astype(str),
            df["steps"].astype(int),
            df["seed"].astype(int),
        )
    )


def find_low_drift_layers(
    n,
    steps=100,
):

    source = (
        ROOT
        / "experiments"
        / "phase2_drift"
        / "metrics"
        / f"ddpm_s{steps}_seed1_rep.csv"
    )

    if not source.exists():
        print(
            "Could not find Phase-2 reference:"
        )
        print(source)

        return list(range(n))

    df = pd.read_csv(source)

    x = df[
        (
            df["token_group"]
            == "previously_unmasked"
        )
        &
        (
            df["changed_token_fraction"] > 0
        )
        &
        (
            df["n_tokens"] > 0
        )
    ].copy()

    x["weighted_h"] = (
        x["h_drift"]
        * x["n_tokens"]
    )

    layer_summary = (
        x.groupby("layer")
        .agg(
            weighted_sum=(
                "weighted_h",
                "sum",
            ),
            weight=(
                "n_tokens",
                "sum",
            ),
        )
    )

    layer_summary[
        "mean_h_drift"
    ] = (
        layer_summary["weighted_sum"]
        /
        layer_summary["weight"]
    )

    selected = (
        layer_summary
        .sort_values("mean_h_drift")
        .head(n)
        .index
        .astype(int)
        .tolist()
    )

    return selected


def parse_output(text):

    metrics = {}

    match = re.search(
        r"INFERENCE_METRICS_JSON=(\{.*\})",
        text,
    )

    if match:

        try:
            metrics = json.loads(
                match.group(1)
            )
        except Exception:
            metrics = {}

    # Fallback if structured metric line is absent
    gen_ppl = metrics.get(
        "gen_ppl"
    )

    gen_valid = metrics.get(
        "gen_ppl_valid",
        False,
    )

    if gen_ppl is None:

        fallback = re.search(
            r"Generative perplexity:\s*"
            r"tensor\(([-+0-9.eE]+|nan)",
            text,
        )

        if fallback:

            value = fallback.group(1)

            if value != "nan":
                gen_ppl = float(value)
                gen_valid = True

    reuse = {}

    match = re.search(
        r"PHASE3A_REUSE_JSON=(\{.*\})",
        text,
    )

    if match:

        try:
            reuse = json.loads(
                match.group(1)
            )
        except Exception:
            reuse = {}

    return metrics, reuse, gen_ppl, gen_valid


def run_one(
    method,
    layers,
    interval,
    steps,
    seed,
):

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    run_id = (
        f"{method}_s{steps}_"
        f"seed{seed}_{timestamp}"
    )

    log_path = (
        RAW_DIR / f"{run_id}.log"
    )

    command = [
        "python",
        "main.py",

        "mode=sample_eval",

        "data=openwebtext-split",

        (
            "data.cache_dir="
            + os.path.expanduser(
                "~/.cache/mdlm/data"
            )
        ),

        "model=small",
        "parameterization=subs",
        "backbone=hf_dit",

        "model.length=1024",

        (
            "eval.checkpoint_path="
            + str(
                ROOT
                / "checkpoints"
                / "mdlm-owt"
            )
        ),

        "sampling.predictor=ddpm",
        f"sampling.steps={steps}",

        "sampling.num_sample_batches=1",

        "loader.global_batch_size=1",
        "loader.eval_global_batch_size=1",
        "loader.eval_batch_size=1",

        f"seed={seed}",

        "+wandb.offline=true",
    ]

    env = os.environ.copy()

    if method != "dense":

        env[
            "MDLM_PHASE3A_STALE_REUSE"
        ] = "1"

        env[
            "MDLM_PHASE3A_STALE_REUSE_LAYERS"
        ] = ",".join(
            str(x)
            for x in layers
        )

        env[
            "MDLM_PHASE3A_STALE_REUSE_INTERVAL"
        ] = str(interval)

    print()
    print(
        "============================================"
    )

    print(
        f"{method}: "
        f"steps={steps}, "
        f"seed={seed}"
    )

    if method != "dense":
        print(
            f"layers={layers}, "
            f"refresh={interval}"
        )

    try:

        result = subprocess.run(
            command,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=1800,
        )

        output = result.stdout
        return_code = result.returncode

    except subprocess.TimeoutExpired as exc:

        output = (
            exc.stdout or ""
        )

        if isinstance(
            output,
            bytes,
        ):
            output = output.decode(
                errors="replace"
            )

        output += (
            "\n\nRUN TIMED OUT AFTER 30 MINUTES\n"
        )

        return_code = 124

    log_path.write_text(
        output,
        errors="replace",
    )

    (
        metrics,
        reuse,
        gen_ppl,
        gen_valid,
    ) = parse_output(output)

    status = (
        "completed"
        if return_code == 0
        else "failed"
    )

    row = {
        "run_id":
            run_id,

        "timestamp":
            timestamp,

        "method":
            method,

        "steps":
            steps,

        "seed":
            seed,

        "layers":
            ",".join(
                str(x)
                for x in layers
            ),

        "n_layers":
            len(layers),

        "refresh_interval":
            (
                interval
                if method != "dense"
                else 1
            ),

        "gen_ppl":
            (
                gen_ppl
                if gen_ppl is not None
                else ""
            ),

        "gen_ppl_valid":
            bool(gen_valid),

        "sample_time_total_sec":
            metrics.get(
                "sample_time_total_sec",
                "",
            ),

        "reuse_fraction":
            reuse.get(
                "reuse_fraction",
                0.0,
            ),

        "reused_layer_token_positions":
            reuse.get(
                "reused_layer_token_positions",
                0,
            ),

        "total_selected_layer_token_positions":
            reuse.get(
                "total_selected_layer_token_positions",
                0,
            ),

        "status":
            status,

        "return_code":
            return_code,

        "log_path":
            str(log_path),
    }

    append_csv(row)

    print(
        f"{status}: "
        f"Gen-PPL={gen_ppl}, "
        f"reuse={row['reuse_fraction']}"
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--steps",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        required=True,
    )

    args = parser.parse_args()


    # -----------------------------------------------------
    # Phase-2-driven layer selection
    # -----------------------------------------------------

    low3 = find_low_drift_layers(
        3
    )

    low6 = find_low_drift_layers(
        6
    )

    print(
        "Lowest-drift 3 layers:",
        low3,
    )

    print(
        "Lowest-drift 6 layers:",
        low6,
    )


    # -----------------------------------------------------
    # Controlled Phase-3 configurations
    # -----------------------------------------------------

    configs = [
        (
            "dense",
            [],
            1,
        ),

        (
            "prefix3_r2",
            [0, 1, 2],
            2,
        ),

        (
            "prefix6_r2",
            [0, 1, 2, 3, 4, 5],
            2,
        ),

        (
            "prefix9_r2",
            list(range(9)),
            2,
        ),

        (
            "lowH3_r2",
            low3,
            2,
        ),

        (
            "lowH6_r2",
            low6,
            2,
        ),

        (
            "lowH6_r4",
            low6,
            4,
        ),

        (
            "lowH6_r8",
            low6,
            8,
        ),
    ]


    done = completed_keys()

    for (
        method,
        layers,
        interval,
    ) in configs:

        for seed in args.seeds:

            key = (
                method,
                args.steps,
                seed,
            )

            if key in done:

                print(
                    f"Skipping completed: {key}"
                )

                continue

            run_one(
                method=method,
                layers=layers,
                interval=interval,
                steps=args.steps,
                seed=seed,
            )


if __name__ == "__main__":
    main()
