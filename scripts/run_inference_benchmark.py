import argparse
import ast
import csv
import json
import math
import os
import re
import subprocess
from datetime import datetime
from pathlib import Path


FIELDS = [
    "run_id",
    "timestamp",
    "model",
    "sampler",
    "steps",
    "repeat",
    "seed",
    "seq_length",
    "batch_size",
    "num_sample_batches",
    "sample_time_total_sec",
    "sample_time_mean_batch_sec",
    "seconds_per_sequence",
    "tokens_per_second",
    "peak_gpu_mb",
    "gen_ppl",
    "gen_ppl_valid",
    "status",
    "return_code",
    "log_path",
    "samples_path",
    "command",
]


def append_csv(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    exists = path.exists()

    with path.open("a", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=FIELDS
        )

        if not exists:
            writer.writeheader()

        writer.writerow(row)


def save_samples(output, path):
    """
    Extract the printed Python list following:
    Text samples: [...]
    """
    match = re.search(
        r"^Text samples:\s*(\[.*\])$",
        output,
        re.MULTILINE,
    )

    if not match:
        return False

    try:
        samples = ast.literal_eval(match.group(1))
    except Exception:
        return False

    with open(path, "w") as f:
        for i, sample in enumerate(samples):
            f.write(
                f"========== SAMPLE {i} ==========\n"
            )
            f.write(sample)
            f.write("\n\n")

    return True


def run_one(args, sampler, steps, repeat):
    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    seed = args.seed + repeat

    run_id = (
        f"{sampler}_s{steps}_"
        f"seed{seed}_{timestamp}"
    )

    raw_dir = Path(args.output_dir) / "raw"
    sample_dir = Path(args.output_dir) / "samples"

    raw_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)

    log_path = raw_dir / f"{run_id}.log"
    samples_path = sample_dir / f"{run_id}.txt"

    command = [
        "python",
        "main.py",

        "mode=sample_eval",

        "data=openwebtext-split",
        f"data.cache_dir={args.data_cache}",

        "model=small",
        "parameterization=subs",
        "backbone=hf_dit",

        f"model.length={args.seq_length}",

        f"eval.checkpoint_path={args.checkpoint}",

        f"sampling.predictor={sampler}",
        f"sampling.steps={steps}",
        f"sampling.num_sample_batches={args.sample_batches}",

        f"loader.global_batch_size={args.batch_size}",
        f"loader.eval_global_batch_size={args.batch_size}",
        f"loader.eval_batch_size={args.batch_size}",

        f"seed={seed}",

        "+wandb.offline=true",
    ]

    print()
    print("=" * 80)
    print(f"RUN: {run_id}")
    print(" ".join(command))
    print("=" * 80)

    output_lines = []

    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    with log_path.open("w") as log_file:
        for line in process.stdout:
            print(line, end="")
            log_file.write(line)
            output_lines.append(line)

    return_code = process.wait()

    output = "".join(output_lines)

    metrics_match = re.search(
        r"INFERENCE_METRICS_JSON=(\{.*\})",
        output,
    )

    metrics = {}

    if metrics_match:
        try:
            metrics = json.loads(
                metrics_match.group(1)
            )
        except json.JSONDecodeError:
            metrics = {}

    samples_saved = save_samples(
        output,
        samples_path,
    )

    if not samples_saved:
        samples_path_value = ""
    else:
        samples_path_value = str(samples_path)

    status = (
        "completed"
        if return_code == 0 and metrics
        else "failed"
    )

    row = {
        "run_id": run_id,
        "timestamp": timestamp,
        "model": "MDLM",
        "sampler": sampler,
        "steps": steps,
        "repeat": repeat,
        "seed": seed,
        "seq_length": args.seq_length,
        "batch_size": args.batch_size,
        "num_sample_batches": args.sample_batches,

        "sample_time_total_sec":
            metrics.get("sample_time_total_sec", ""),

        "sample_time_mean_batch_sec":
            metrics.get("sample_time_mean_batch_sec", ""),

        "seconds_per_sequence":
            metrics.get("seconds_per_sequence", ""),

        "tokens_per_second":
            metrics.get("tokens_per_second", ""),

        "peak_gpu_mb":
            metrics.get("peak_gpu_mb", ""),

        # None becomes blank in CSV.
        "gen_ppl":
            metrics.get("gen_ppl", ""),

        "gen_ppl_valid":
            metrics.get("gen_ppl_valid", False),

        "status": status,
        "return_code": return_code,
        "log_path": str(log_path),
        "samples_path": samples_path_value,
        "command": " ".join(command),
    }

    append_csv(
        Path(args.output_dir) / "metrics" / "inference.csv",
        row,
    )

    print()
    print("Saved:")
    print(
        Path(args.output_dir) / "metrics" / "inference.csv"
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        default="checkpoints/mdlm-owt",
    )

    parser.add_argument(
        "--data-cache",
        default=os.path.expanduser(
            "~/.cache/mdlm/data"
        ),
    )

    parser.add_argument(
        "--output-dir",
        default="experiments/phase1_baseline",
    )

    parser.add_argument(
        "--samplers",
        nargs="+",
        default=["ddpm_cache"],
    )

    parser.add_argument(
        "--steps",
        nargs="+",
        type=int,
        default=[25, 50, 100, 200],
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--seq-length",
        type=int,
        default=1024,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--sample-batches",
        type=int,
        default=1,
    )

    args = parser.parse_args()

    args.checkpoint = str(
    Path(args.checkpoint).expanduser().resolve()
    )

    args.data_cache = str(
        Path(args.data_cache).expanduser().resolve()
    )

    args.output_dir = str(
        Path(args.output_dir).expanduser().resolve()
    )

    if not Path(args.checkpoint).exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {args.checkpoint}"
        )

    for sampler in args.samplers:
        for steps in args.steps:
            for repeat in range(args.repeats):
                run_one(
                    args,
                    sampler,
                    steps,
                    repeat,
                )


if __name__ == "__main__":
    main()
