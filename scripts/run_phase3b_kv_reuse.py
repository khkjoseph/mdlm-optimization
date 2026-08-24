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
    / "phase3b_kv_reuse"
)

METRICS_DIR = OUTPUT_DIR / "metrics"
RAW_DIR = OUTPUT_DIR / "raw"

METRICS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RAW_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CSV_PATH = (
    METRICS_DIR
    / "phase3b_runs.csv"
)


FIELDS = [
    "run_id",
    "timestamp",
    "method",
    "steps",
    "seed",
    "layers",
    "start_frac",
    "end_frac",
    "refresh_interval",
    "max_tokens_per_layer",

    "gen_ppl",
    "gen_ppl_valid",

    "sample_time_total_sec",

    "reused_token_positions",
    "reused_kv_vectors",

    "reuse_fraction_total",
    "reuse_fraction_window",
    "reuse_fraction_eligible",

    "mean_cache_age_steps",

    "reuse_events",
    "refresh_events",
    "skipped_budget_events",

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

    x = df[
        df["status"] == "completed"
    ]

    return set(
        zip(
            x["method"].astype(str),
            x["steps"].astype(int),
            x["seed"].astype(int),
        )
    )


def parse_output(text):

    metrics = {}
    reuse = {}

    match = re.search(
        r"INFERENCE_METRICS_JSON="
        r"(\{[^\n]*\})",
        text,
    )

    if match:
        try:
            metrics = json.loads(
                match.group(1)
            )
        except Exception:
            metrics = {}

    match = re.search(
        r"PHASE3B_KV_REUSE_JSON="
        r"(\{[^\n]*\})",
        text,
    )

    if match:
        try:
            reuse = json.loads(
                match.group(1)
            )
        except Exception:
            reuse = {}

    gen_ppl = metrics.get(
        "gen_ppl",
        None,
    )

    gen_valid = bool(
        metrics.get(
            "gen_ppl_valid",
            False,
        )
    )

    # Fallback for older main.py output.
    if gen_ppl is None:

        match = re.search(
            r"Generative perplexity:\s*"
            r"tensor\(([-+0-9.eE]+|nan)",
            text,
        )

        if match:

            value = match.group(1)

            if value != "nan":
                gen_ppl = float(value)
                gen_valid = True

    return (
        metrics,
        reuse,
        gen_ppl,
        gen_valid,
    )


def clean_phase_env(env):

    for key in list(env.keys()):

        if (
            key.startswith(
                "MDLM_PHASE3A_"
            )
            or key.startswith(
                "MDLM_PHASE3B_"
            )
        ):
            env.pop(key)

    return env


def run_one(
    config,
    steps,
    seed,
):

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    method = config["method"]

    run_id = (
        f"{method}_"
        f"s{steps}_"
        f"seed{seed}_"
        f"{timestamp}"
    )

    log_path = (
        RAW_DIR
        / f"{run_id}.log"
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

    env = clean_phase_env(
        os.environ.copy()
    )

    if method != "dense":

        env[
            "MDLM_PHASE3B_KV_REUSE"
        ] = "1"

        env[
            "MDLM_PHASE3B_KV_REUSE_LAYERS"
        ] = ",".join(
            str(x)
            for x in config["layers"]
        )

        env[
            "MDLM_PHASE3B_KV_START_FRAC"
        ] = str(
            config["start_frac"]
        )

        env[
            "MDLM_PHASE3B_KV_END_FRAC"
        ] = str(
            config["end_frac"]
        )

        env[
            "MDLM_PHASE3B_KV_INTERVAL"
        ] = str(
            config["refresh_interval"]
        )

        env[
            "MDLM_PHASE3B_KV_MAX_TOKENS"
        ] = str(
            config["max_tokens"]
        )

        env[
            "MDLM_PHASE3B_KV_SEED"
        ] = str(
            123 + seed
        )

        env[
            "MDLM_PHASE3B_KV_REQUIRE_FULL_BUDGET"
        ] = "1"

    print()
    print(
        "=========================================="
    )

    print(
        f"Phase 3B | "
        f"{method} | "
        f"steps={steps} | "
        f"seed={seed}"
    )

    print(
        "=========================================="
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

        output = exc.stdout or ""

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
                for x in config.get(
                    "layers",
                    [],
                )
            ),

        "start_frac":
            config.get(
                "start_frac",
                "",
            ),

        "end_frac":
            config.get(
                "end_frac",
                "",
            ),

        "refresh_interval":
            config.get(
                "refresh_interval",
                "",
            ),

        "max_tokens_per_layer":
            config.get(
                "max_tokens",
                "",
            ),

        "gen_ppl":
            (
                gen_ppl
                if gen_ppl is not None
                else ""
            ),

        "gen_ppl_valid":
            gen_valid,

        "sample_time_total_sec":
            metrics.get(
                "sample_time_total_sec",
                "",
            ),

        "reused_token_positions":
            reuse.get(
                "reused_token_positions",
                0,
            ),

        "reused_kv_vectors":
            reuse.get(
                "reused_kv_vectors",
                0,
            ),

        "reuse_fraction_total":
            reuse.get(
                "reuse_fraction_total",
                0.0,
            ),

        "reuse_fraction_window":
            reuse.get(
                "reuse_fraction_window",
                0.0,
            ),

        "reuse_fraction_eligible":
            reuse.get(
                "reuse_fraction_eligible",
                0.0,
            ),

        "mean_cache_age_steps":
            reuse.get(
                "mean_cache_age_steps",
                0.0,
            ),

        "reuse_events":
            reuse.get(
                "reuse_events",
                0,
            ),

        "refresh_events":
            reuse.get(
                "refresh_events",
                0,
            ),

        "skipped_budget_events":
            reuse.get(
                "skipped_budget_events",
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
        f"{status} | "
        f"Gen-PPL={gen_ppl} | "
        f"reused="
        f"{row['reused_token_positions']} | "
        f"fraction="
        f"{row['reuse_fraction_total']:.6f}"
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

    all_layers = list(
        range(12)
    )

    # -----------------------------------------------------
    # Core suite
    #
    # Early and late have:
    # - same layers
    # - same window size
    # - same max tokens
    # - same refresh interval
    #
    # This makes timing of reuse the main variable.
    # -----------------------------------------------------

    configs = [
        {
            "method":
                "dense",

            "layers":
                [],

            "start_frac":
                "",

            "end_frac":
                "",

            "refresh_interval":
                "",

            "max_tokens":
                "",
        },

        {
            "method":
                "kv_early_r2",

            "layers":
                all_layers,

            "start_frac":
                0.00,

            "end_frac":
                0.25,

            "refresh_interval":
                2,

            "max_tokens":
                32,
        },

        {
            "method":
                "kv_late_r2",

            "layers":
                all_layers,

            "start_frac":
                0.75,

            "end_frac":
                1.00,

            "refresh_interval":
                2,

            "max_tokens":
                32,
        },

        {
            "method":
                "kv_uniform_r2",

            "layers":
                all_layers,

            "start_frac":
                0.00,

            "end_frac":
                1.00,

            "refresh_interval":
                2,

            "max_tokens":
                32,
        },
    ]

    done = completed_keys()

    for config in configs:

        for seed in args.seeds:

            key = (
                config["method"],
                args.steps,
                seed,
            )

            if key in done:

                print(
                    "Skipping completed:",
                    key,
                )

                continue

            run_one(
                config=config,
                steps=args.steps,
                seed=seed,
            )


if __name__ == "__main__":
    main()
