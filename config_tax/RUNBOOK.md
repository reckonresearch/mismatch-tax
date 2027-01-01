# H3 runbook: two cards, one command each

Registered protocol: HYPOTHESIS.md, section H3. Do not change `protocol.py`,
`run.py`, `analyze.py` or `compare.py` after registration; a change voids H3.

## Hardware
- Reference: 1x NVIDIA H100 SXM 80GB (not PCIe). About 12 GPU-hours [EST].
- Test: 1x AMD MI300X 192GB. About 12 GPU-hours [EST].
- Same vLLM release on both. Record it before the first server starts (run.py does).

## H100 SXM
    nvidia-smi -q > results/h100-sxm.identity.txt        # captured silicon identity
    pip install "vllm==<release>"                          # pin; same release on MI300X
    huggingface-cli login                                  # Llama-3 access, done by the operator
    python config_tax/run.py --card h100-sxm --out results/h100-sxm.jsonl

## MI300X
    rocm-smi --showserial --showproductname > results/mi300x.identity.txt
    # use the ROCm vLLM build of the same <release>
    python config_tax/run.py --card mi300x --out results/mi300x.jsonl

## Verdicts
    python config_tax/analyze.py results/h100-sxm.jsonl
    python config_tax/analyze.py results/mi300x.jsonl
    python config_tax/compare.py results/h100-sxm.jsonl results/mi300x.jsonl

Commit both run files, both identity files and the printed verdicts to
RESULTS.md, whatever they show.
