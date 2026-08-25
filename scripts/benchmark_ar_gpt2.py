import csv
import time
from pathlib import Path

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)


OUT = Path(
    "experiments/phase4_selective/"
    "metrics/ar_gpt2_runtime.csv"
)

OUT.parent.mkdir(
    parents=True,
    exist_ok=True,
)


device = "cuda"

tokenizer = (
    AutoTokenizer
    .from_pretrained("gpt2")
)

model = (
    AutoModelForCausalLM
    .from_pretrained(
        "gpt2",
        torch_dtype=torch.bfloat16,
    )
    .to(device)
    .eval()
)


input_ids = torch.tensor(
    [[tokenizer.bos_token_id]],
    device=device,
)


# Warmup
with torch.no_grad():

    _ = model.generate(
        input_ids,
        max_new_tokens=32,
        do_sample=True,
        use_cache=True,
        pad_token_id=tokenizer.eos_token_id,
    )


rows = []

for seed in [1, 2, 3]:

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    torch.cuda.synchronize()

    start = time.perf_counter()

    with torch.no_grad():

        output = model.generate(
            input_ids,
            max_new_tokens=1023,
            min_new_tokens=1023,
            do_sample=True,
            temperature=1.0,
            use_cache=True,
            eos_token_id=None,
            pad_token_id=tokenizer.eos_token_id,
        )

    torch.cuda.synchronize()

    elapsed = (
        time.perf_counter()
        - start
    )

    generated = (
        output.shape[1]
        - input_ids.shape[1]
    )

    peak_mb = (
        torch.cuda
        .max_memory_allocated()
        / 1024**2
    )

    rows.append(
        {
            "model":
                "gpt2",

            "seed":
                seed,

            "generated_tokens":
                generated,

            "seconds_per_sequence":
                elapsed,

            "tokens_per_second":
                generated / elapsed,

            "peak_gpu_mb":
                peak_mb,
        }
    )


with OUT.open(
    "w",
    newline="",
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=rows[0].keys(),
    )

    writer.writeheader()
    writer.writerows(rows)


print()
print("===== GPT-2 AR + KV CACHE =====")

for row in rows:
    print(row)

print()
print("Saved:", OUT)

