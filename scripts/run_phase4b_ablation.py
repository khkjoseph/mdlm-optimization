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
    / "phase4b_ablation"
)

METRICS = OUT / "metrics"
RAW = OUT / "raw"
TRACES = OUT / "traces"
PLOTS = OUT / "plots"

for p in [
    METRICS,
    RAW,
    TRACES,
    PLOTS,
]:
    p.mkdir(
        parents=True,
        exist_ok=True,
    )


CSV_PATH = (
    METRICS
    / "phase4b_runs.csv"
)


FIELDS = [
    "run_id",
    "timestamp",
    "method",
    "steps",
    "seed",

    "policy",
    "start_frac",
    "refresh_interval",
    "grace_steps",
    "sparse_head",

    "gen_ppl",
    "gen_ppl_valid",

    "seconds_per_sequence",
    "tokens_per_second",
    "peak_gpu_mb",

    "mean_active_fraction",
    "mean_mask_fraction",

    "estimated_compute_ratio",
    "estimated_compute_reduction",

    "status",
    "return_code",

    "log_path",
    "trace_path",
]


CONFIGS = [
    {
        "method":
            "original_dense",

        "phase4":
            False,
    },

    {
        "method":
            "phase4_dense",

        "phase4":
            True,

        "policy":
            "dense",

        "start":
            0.75,

        "interval":
            2,

        "grace":
            1,

        "sparse_head":
            False,
    },

    {
        "method":
            "head_only",

        "phase4":
            True,

        "policy":
            "dense",

        "start":
            0.75,

        "interval":
            2,

        "grace":
            1,

        "sparse_head":
            True,
    },

    {
        "method":
            "selective_r2",

        "phase4":
            True,

        "policy":
            "selective",

        "start":
            0.75,

        "interval":
            2,

        "grace":
            1,

        "sparse_head":
            False,
    },

    {
        "method":
            "combined_r2",

        "phase4":
            True,

        "policy":
            "selective",

        "start":
            0.75,

        "interval":
            2,

        "grace":
            1,

        "sparse_head":
            True,
    },

    {
        "method":
            "selective_r4",

        "phase4":
            True,

        "policy":
            "selective",

        "start":
            0.75,

        "interval":
            4,

        "grace":
            1,

        "sparse_head":
            False,
    },

    {
        "method":
            "combined_r4",

        "phase4":
            True,

        "policy":
            "selective",

        "start":
            0.75,

        "interval":
            4,

        "grace":
            1,

        "sparse_head":
            True,
    },
]


def append_row(row):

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


def clean_env():

    env = os.environ.copy()

    for key in list(
        env.keys()
    ):
        if key.startswith(
            "MDLM_PHASE4"
        ):
            env.pop(key)

    return env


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


def run_one(
    config,
    steps,
    seed,
):

    method = config["method"]

    timestamp = (
        datetime.now()
        .strftime(
            "%Y%m%d_%H%M%S"
        )
    )

    run_id = (
        f"{method}"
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

    if config["phase4"]:

        env[
            "MDLM_PHASE4"
        ] = "1"

        env[
            "MDLM_PHASE4_POLICY"
        ] = config["policy"]

        env[
            "MDLM_PHASE4_START_FRAC"
        ] = str(
            config["start"]
        )

        env[
            "MDLM_PHASE4_REFRESH_INTERVAL"
        ] = str(
            config["interval"]
        )

        env[
            "MDLM_PHASE4_GRACE_STEPS"
        ] = str(
            config["grace"]
        )

        env[
            "MDLM_PHASE4_SPARSE_HEAD"
        ] = (
            "1"
            if config[
                "sparse_head"
            ]
            else "0"
        )

        env[
            "MDLM_PHASE4_TRACE_CSV"
        ] = str(
            trace_path
        )

    print()
    print(
        "======================================"
    )

    print(
        f"{method} | "
        f"steps={steps} | "
        f"seed={seed}"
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

        output = result.stdout
        return_code = (
            result.returncode
        )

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
            "\nRUN TIMED OUT\n"
        )

        return_code = 124


    log_path.write_text(
        output,
        errors="replace",
    )


    inference = parse_json_line(
        output,
        "INFERENCE_METRICS_JSON=",
    )

    phase4 = parse_json_line(
        output,
        "PHASE4_METRICS_JSON=",
    )


    gen_ppl = inference.get(
        "gen_ppl",
        None,
    )

    gen_valid = bool(
        inference.get(
            "gen_ppl_valid",
            False,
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

        "timestamp":
            timestamp,

        "method":
            method,

        "steps":
            steps,

        "seed":
            seed,

        "policy":
            config.get(
                "policy",
                "stock",
            ),

        "start_frac":
            config.get(
                "start",
                "",
            ),

        "refresh_interval":
            config.get(
                "interval",
                "",
            ),

        "grace_steps":
            config.get(
                "grace",
                "",
            ),

        "sparse_head":
            config.get(
                "sparse_head",
                False,
            ),

        "gen_ppl":
            (
                gen_ppl
                if gen_ppl is not None
                else ""
            ),

        "gen_ppl_valid":
            gen_valid,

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
            phase4.get(
                "mean_active_fraction",
                1.0,
            ),

        "mean_mask_fraction":
            phase4.get(
                "mean_mask_fraction",
                "",
            ),

        "estimated_compute_ratio":
            phase4.get(
                "estimated_compute_ratio",
                1.0,
            ),

        "estimated_compute_reduction":
            phase4.get(
                "estimated_compute_reduction",
                0.0,
            ),

        "status":
            status,

        "return_code":
            return_code,

        "log_path":
            str(log_path),

        "trace_path":
            (
                str(trace_path)
                if config["phase4"]
                else ""
            ),
    }


    append_row(row)


    print(
        f"{status} | "
        f"PPL={gen_ppl} | "
        f"time="
        f"{row['seconds_per_sequence']} | "
        f"compute reduction="
        f"{row['estimated_compute_reduction']}"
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
        default=[1, 2, 3],
    )

    args = parser.parse_args()


    for config in CONFIGS:

        for seed in args.seeds:

            run_one(
                config=config,
                steps=args.steps,
                seed=seed,
            )


if __name__ == "__main__":
    main()
