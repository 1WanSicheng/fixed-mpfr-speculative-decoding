"""Public fixed-MPFR entry points.

This module pins the intended engineering configuration for the cleaned
repository and re-exports the optimized cumulative MPFR implementation.
"""
from __future__ import annotations

import os


def configure_fixed_mpfr() -> None:
    """Set environment defaults for the fixed cumulative MPFR path."""
    os.environ.setdefault("MPFR_BUDGET_POLICY", "fixed")
    os.environ.setdefault("MPFR_PROPOSAL_MODE", "tree")
    os.environ.setdefault("MPFR_SPARSE_NOISE_MODE", "hybrid")
    os.environ.setdefault("MPFR_MATERIALIZE_OUTPUT_LOGPROBS", "0")


configure_fixed_mpfr()

from .mpfr_batched_torchgen_cached import (  # noqa: E402,F401
    MPFRCachedBlock,
    finite_multi_draft_pfr_cached_generator,
    finite_multi_draft_pfr_cached_sample_generator,
    mpfr_array_torchgen_cached_block,
    mpfr_batched_torchgen_cached_block,
)

