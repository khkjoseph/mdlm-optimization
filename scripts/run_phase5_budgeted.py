import argparse
import csv
import json
import os
import re
import subprocess
from datetime import datetime
from pathlib import Path


ROOT = Path.cwd()

OUT = (
    ROOT
    / "experiments"
    / "phase5_budgeted"
)

METRICS = OUT / "metrics"
RAW = OUT / "raw"
TRACES = OUT / "traces"

for path in [
    METRICS,
    RAW,
    TRACES,
]:
    path.mkdir(
        parents=True,
        exist_ok=True,
    )


CSV_PATH = (
    METRICS
    / "phase5_runs.csv"
)


FIELDS = [
    "run_id",
    "method",
    "steps",
    "seed",

    "mode",
    "budget",

    "gen_ppl",
    "gen_ppl_valid",

    "seconds_per_sequence",
    "tokens_per_second",
    "peak_gpu_mb",

    "mean_active_fraction",
    "actual_optional_refresh_fraction",

    "transformer_compute_reduction",
    "total_compute_reduction",

    "mean_refreshed_sensitivity",
    "mean_skipped_sensitivity",

    "status",
    "return_code",

    "log_path",
    "trace_path",
]


CONFIGS = [
    {
        "method":
            "dense",

        "mode":
            "dense",

        "budget":
            1.0,

        "policy":
            "b50",
    },

    {
        "method":
            "uniform_b50",

        "mode":
            "uniform",

        "budget":
            0.50,

        "policy":
            "b50",
    },

    {
        "method":
            "sensitivity_b50",

        "mode":
            "sensitivity",

        "budget":
            0.50,

        "policy":
            "b50",
    },

    {
        "method":
            "uniform_b25",

        "mode":
            "uniform",

        "budget":
            0.25,

        "policy":
            "b25",
    },

    {
        "method":
            "sensitivity_b25",

        "mode":
            "sensitivity",

        "budget":
            0.25,

        "policy":
            "b25",
    },
]


def append_row(
    row,
):

    exists = (
        CSV_PATH.exists()
    )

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

        writer.writerow(
            row
        )


def parse_json_line(
    text,
    prefix,
):

    match = re.search(
        re.escape(prefix)
        + r"(\{[^\n]*\})",
        text,
    )

    if not match:
        return {}

    try:
        return json.loads(
            match.group(1)
        )
    except Exception:
        return {}


def clean_env():

    env = os.environ.copy()

    for key in list(
        env.keys()
    ):

        if key.startswith(
            "MDLM_PHASE"
        ):
            env.pop(
                key
            )

    return env


def run_one(
    config,
    steps,
    seed,
):

    timestamp = (
        datetime.now()
        .strftime(
            "%Y%m%d_%H%M%S"
        )
    )

    run_id = (
        f"{config['method']}"
        f"_s{steps}"
        f"_seed{seed}"
        f"_{timestamp}"
    )

    log_path = (
        RAW
        / f"{run_id}.log"
    )

    trace_path = (
        TRACES
        / f"{run_id}.csv"
    )

    policy_path = (
        OUT
        / "policies"
        / (
            "sensitivity_"
            + config[
                "policy"
            ]
            + ".json"
        )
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


    env = clean_env()

    env["MDLM_PHASE5"] = "1"

    env[
        "MDLM_PHASE5_MODE"
    ] = config["mode"]

    env[
        "MDLM_PHASE5_BUDGET"
    ] = str(
        config["budget"]
    )

    env[
        "MDLM_PHASE5_POLICY_JSON"
    ] = str(
        policy_path
    )

    env[
        "MDLM_PHASE5_GRACE_STEPS"
    ] = "1"

    env[
        "MDLM_PHASE5_TRACE_CSV"
    ] = str(
        trace_path
    )


    print()
    print(
        "======================================"
    )

    print(
        config["method"],
        "steps=",
        steps,
        "seed=",
        seed,
    )

    print(
        "======================================"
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

        output = (
            result.stdout
        )

        return_code = (
            result.returncode
        )


    except (
        subprocess.TimeoutExpired
    ) as exc:

        output = (
            exc.stdout or ""
        )

        if isinstance(
            output,
            bytes,
        ):

            output = (
                output.decode(
                    errors="replace"
                )
            )

        return_code = 124


    log_path.write_text(
        output,
        errors="replace",
    )


    inference = (
        parse_json_line(
            output,
            "INFERENCE_METRICS_JSON=",
        )
    )

    phase5 = (
        parse_json_line(
            output,
            "PHASE5_METRICS_JSON=",
        )
    )


    status = (
        "completed"
        if return_code == 0
        else "failed"
    )


    row = {
        "run_id":
            run_id,

        "method":
            config["method"],

        "steps":
            steps,

        "seed":
            seed,

        "mode":
            config["mode"],

        "budget":
            config["budget"],

        "gen_ppl":
            inference.get(
                "gen_ppl",
                "",
            ),

        "gen_ppl_valid":
            inference.get(
                "gen_ppl_valid",
                False,
            ),

        "seconds_per_sequence":
            inference.get(
                "seconds_per_sequence",
                "",
            ),

        "tokens_per_second":
            inference.get(
                "tokens_per_second",
                "",
            ),

        "peak_gpu_mb":
            inference.get(
                "peak_gpu_mb",
                "",
            ),

        "mean_active_fraction":
            phase5.get(
                "mean_active_fraction",
                "",
            ),

        "actual_optional_refresh_fraction":
            phase5.get(
                "actual_optional_refresh_fraction",
                "",
            ),

        "transformer_compute_reduction":
            phase5.get(
                "transformer_compute_reduction",
                "",
            ),

        "total_compute_reduction":
            phase5.get(
                "total_compute_reduction",
                "",
            ),

        "mean_refreshed_sensitivity":
            phase5.get(
                "mean_refreshed_sensitivity",
                "",
            ),

        "mean_skipped_sensitivity":
            phase5.get(
                "mean_skipped_sensitivity",
                "",
            ),

        "status":
            status,

        "return_code":
            return_code,

        "log_path":
            str(log_path),

        "trace_path":
            str(trace_path),
    }


    append_row(
        row
    )


    print(
        status,
        "| PPL=",
        row["gen_ppl"],
        "| transformer reduction=",
        row[
            "transformer_compute_reduction"
        ],
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--steps",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[
            1,
            2,
            3,
        ],
    )

    args = parser.parse_args()


    for config in CONFIGS:

        for seed in args.seeds:

            run_one(
                config,
                args.steps,
                seed,
            )


if __name__ == "__main__":
    main()
