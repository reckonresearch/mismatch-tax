# Pre-registered hypotheses

> **Record note (2026-11-18).** This template was committed with its dates and
> intervals blank in commit 60f53dd on 2026-11-09, four minutes before the first
> measured results were committed, and was never filled. The first run is
> exploratory. The template below is kept unchanged as the record; the next
> registration goes in a new dated section, filled in and committed before any
> data for that run exists.


Fill in and commit this file BEFORE running either tool on `data/measured/`.
The commit timestamp is the registration. Results go in RESULTS.md afterward,
whatever they are.

## H1. Mismatch Tax (mismatch_tax.py)

Registered: YYYY-MM-DD by Sidney Scott

Claim: on the five bf16 Llama-3-8B cells, the median decode mismatch tax
(1 - roofline_step / measured_tpot) will fall between ____ and ____ across
silicon, and the MI300X cell will show a median tax of ____ ± ____.

Known confounds, declared in advance:
- MI300X, L40S, H100 PCIe cells are `self_reported` silicon provenance.
- Serving-stack version varies across cells; a >2x version effect on identical
  hardware has been observed previously.
- Roofline assumes no compute/memory overlap and bf16 weights read once per
  step; both bias the roofline optimistic, so the tax is an upper bound on
  stack inefficiency and a lower bound on nothing.

Falsified if: the measured median falls outside the stated interval.

## H2. Dispatch saving (dispatch/solve.py)

Registered: YYYY-MM-DD by Sidney Scott

Setup: demand vector from the first ____ minutes of ____ (public trace),
SLOs as stated in dispatch/demand.trace.yaml, prices from rental invoices at
capture time (dispatch/prices.yaml, status: measured).

Claim: measured-curve dispatch across the five silicon will cost ____% less
per served token than the homogeneous-best baseline, and ____% less than the
uniform baseline.

Falsified if: saving vs homogeneous-best is below ____%.

What a null result would mean: at this fleet size and SLO mix, silicon
heterogeneity does not pay for its routing complexity, which bounds the
Mismatch Tax thesis rather than supporting it. That is a publishable result.

## H3. Configuration Tax, first direct measurement (config_tax/)

Registered: on the date of the commit that adds this section, by Sidney Scott.
No data for this run exists at that commit. Protocol: `config_tax/protocol.py`,
`run.py`, `analyze.py`, `compare.py` as committed with this section.

Quantity: the Configuration Tax, the same-chip gap between vLLM's default
configuration and the best configuration a bounded expert search finds on the
same workload.

    CT(point) = 1 - mean(default throughput) / mean(confirmed tuned throughput)

The default is itself a candidate in the search, so CT is ~0 where no knob
helps; it is never driven negative by a search that only finds worse settings.

Setup, fixed before any data:
- Reference card: H100 SXM, the dominant vendor's flagship and vLLM's primary
  target. Test card: MI300X, the leading non-dominant-vendor card. One run file
  per card, same vLLM release on both, recorded in each file's header; a release
  change mid-run voids that file.
- Model: Llama-3-8B-Instruct, bf16 weights and KV cache. Precision never varies.
- Default: vLLM defaults, only model and dtype set.
- Search: 24 configurations sampled with seed 20261228 from the valid part of a
  declared grid (max-num-seqs, max-num-batched-tokens, chunked prefill, prefix
  caching, GPU memory share). Invalid combinations are removed before sampling.
- Workload: 30 points, inputs 513/2,049/7,681, outputs 128/256, concurrency
  1/8/32/128/512. The two high-concurrency levels are what make batch and memory
  knobs bind; at 32 and below every max-num-seqs in the grid is idle.
- Winner's curse: the best candidate per point is re-run 3 fresh times; only
  those runs form the tuned side.
- Primary metric: output tokens per second. Secondary: request goodput at
  TTFT <= 500 ms and TPOT <= 30 ms.
- Intervals: 95% bootstrap, 10,000 draws, resampling repetitions and points.

Claims (thresholds are the author's choice, set before data):
- **H3a.** On H100 SXM the median CT lies in [0.00, 0.15]. A mature stack on its
  primary target should leave little for serving knobs to recover.
- **H3b.** On MI300X the median CT exceeds the H100 SXM median by at least 0.05.
  This is the comparative claim Compute 2030 rests on: configuration loss is
  larger where the toolchain is less mature.

Falsified if: H3a, the H100 SXM median falls outside [0.00, 0.15]. H3b, the
MI300X minus H100 SXM gap in medians is below 0.05. Compute 2030 falsifier 01
triggers if H3b fails or if the MI300X median is itself below 0.10. A low
H100 SXM value alone does not trigger it: the scenario predicts it.

Known confounds, declared in advance:
- The search covers serving knobs only. Kernel, compiler and attention-backend
  tuning, which is where much of the gap on new silicon is expected to sit, is
  outside it, so CT here is a lower bound on the full Configuration Tax.
- 24 configurations is a bounded search; the tuned side is a lower bound on what
  an expert reaches.
- Random-token prompts have no shared prefixes, so prefix caching cannot help.
- One serving stack. vLLM's ROCm and CUDA paths differ in maturity by design;
  that difference is part of what H3b measures, not a nuisance.
- MI300X silicon identity must be captured on the box (rocm-smi), not
  self-reported, or the MI300X file does not count.

Compute: about 12 GPU-hours per card [EST], two cards.

Results go in RESULTS.md afterward, whatever they are.
