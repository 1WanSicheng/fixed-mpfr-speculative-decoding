# Fixed MPFR for Speculative Decoding

This repository is a cleaned engineering snapshot of the optimized fixed-MPFR
implementation used for speculative decoding throughput diagnosis.

The code focuses on the fixed cumulative MPFR path:

- no proposal budget shaping;
- no Path-MPFR;
- no value/rate frontier schedules;
- no no-cumsum matrix-top-B proposal variant;
- target verification remains the distribution-defining step.

The main engineering goal is to keep the original MPFR semantics while reducing
practical overhead in draft-tree construction, target verification, and cache
management.

## What Is Included

- `MPFR_spec/mpfr_batched_torchgen_cached.py`
  - optimized fixed MPFR block implementation;
  - cache-aware target and draft execution;
  - array-based draft-tree representation;
  - lazy target logprob access;
  - sparse keyed MPFR sampling path.
- `MPFR_spec/profile_mpfr_blocks.py`
  - block-level profiler for MPFR and invariant multi-draft baselines;
  - reports token rate, AATPS, draft-tree time, target-forward time, and cache counters.
- `accuwm/`
  - PFR/MPFR sampling utilities and invariant baseline support.
- `unbiased_watermark/`
  - watermark scoring utilities needed by the PFR path.
- `docs/fixed_mpfr_engineering_notes.md`
  - notes on the fixed MPFR engineering changes.
- `docs/mpfr_pfr_theory_notes.md`
  - theory notes aligning functional representation, PFR, MPFR, and target verification.

Large datasets, model weights, raw outputs, profiling CSVs, and private keys are
intentionally excluded.

## Fixed MPFR Configuration

The fixed path is selected by default, but the following environment variables
make the intended configuration explicit:

```bash
export MPFR_BUDGET_POLICY=fixed
export MPFR_PROPOSAL_MODE=tree
export MPFR_SPARSE_NOISE_MODE=hybrid
export MPFR_MATERIALIZE_OUTPUT_LOGPROBS=0
```

On PowerShell:

```powershell
$env:MPFR_BUDGET_POLICY = "fixed"
$env:MPFR_PROPOSAL_MODE = "tree"
$env:MPFR_SPARSE_NOISE_MODE = "hybrid"
$env:MPFR_MATERIALIZE_OUTPUT_LOGPROBS = "0"
```

## Example Profiling Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run a small profiling job:

```bash
python MPFR_spec/profile_mpfr_blocks.py \
  --config configs/fixed_mpfr_profile_qwen.json \
  --decoders mpfr,invariant \
  --samples 20 \
  --lookaheads 8 \
  --num-drafts 8
```

For the full engineering comparison used in the notes, increase `--samples` to
`500`.

## Reference Result

In the 500-sample Qwen2.5-7B / Qwen2.5-0.5B setting with `L=8, B=8`, the current
fixed MPFR path produced:

```text
fixed MPFR:
token_rate = 31.4761
AATPS      = 4.1674

invariant reference:
token_rate = 32.7502
AATPS      = 4.0935
```

The fixed MPFR path achieved higher AATPS but remained slightly behind the
invariant baseline in token rate. Profiling indicates that the remaining gap is
dominated by data-dependent draft-tree construction rather than target forward
cost alone.

## Notes

This is a research and engineering prototype. It is intended to demonstrate the
MPFR implementation, profiling workflow, and optimization direction, not to be a
drop-in production decoding library.

