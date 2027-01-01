"""Shared definitions for the Configuration Tax run (H3 in HYPOTHESIS.md).

Everything that decides the result is fixed here, before any data exists:
the default configuration, the tuning search space and budget, the workload
points, and the seed. Changing any of it after registration voids H3.
"""
import itertools
import random

MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"
DTYPE = "bfloat16"          # precision is held fixed: no fp8 weights or KV cache
SEED = 20261228
TUNING_BUDGET = 24          # server configurations searched per card
REPS_CONFIRM = 3            # fresh repetitions for default and for each winner
MAX_MODEL_LEN = 8192        # Llama-3-8B context; bounds max-num-batched-tokens when chunked prefill is off

# The vLLM release is pinned by the run itself: run.py records `vllm --version`
# before the first server starts and refuses to continue if it changes mid-run.

# Default = vLLM's own defaults with only model and dtype set.
DEFAULT = {}

# Expert search space: serving knobs only. Nothing here changes the numerics.
SPACE = {
    "max-num-seqs": [64, 128, 256, 512],
    "max-num-batched-tokens": [2048, 4096, 8192, 16384],
    "enable-chunked-prefill": [True, False],
    "enable-prefix-caching": [True, False],
    "gpu-memory-utilization": [0.90, 0.95],
}

# Workload points, taken from the Berth corpus shape.
INPUT_LENS = [513, 2049, 7681]
OUTPUT_LENS = [128, 256]
# 1, 8, 32 cannot exercise batch-size knobs (every max-num-seqs in SPACE is >= 64);
# 128 and 512 put the scheduler, batch limits and KV capacity under load.
CONCURRENCY = [1, 8, 32, 128, 512]
POINTS = [
    {"point_id": f"in{i}_out{o}_c{c}", "input_len": i, "output_len": o, "concurrency": c}
    for i, o, c in itertools.product(INPUT_LENS, OUTPUT_LENS, CONCURRENCY)
]

# Secondary metric: SLO goodput at the MLPerf-style interactive bound.
SLO = {"ttft_ms": 500, "tpot_ms": 30}


def valid(cfg):
    """vLLM refuses to start when chunked prefill is off and the token budget is below
    the context length. Such configs are removed before sampling, not discovered mid-run."""
    return cfg["enable-chunked-prefill"] or cfg["max-num-batched-tokens"] >= MAX_MODEL_LEN


def num_prompts(concurrency):
    """At least 64 requests, and 4 full waves at the given concurrency."""
    return max(64, 4 * concurrency)


def tuning_configs():
    """The seeded, pre-declared sample of the valid search space."""
    grid = [dict(zip(SPACE, v)) for v in itertools.product(*SPACE.values())]
    grid = [c for c in grid if valid(c)]
    rng = random.Random(SEED)
    return rng.sample(grid, TUNING_BUDGET)
