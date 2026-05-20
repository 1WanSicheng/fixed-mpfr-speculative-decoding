"""
Cache-aware variant of mpfr_batched_torchgen.

Same algorithm as mpfr_batched_torchgen.py (MPFR_spec direct-finite MPFR with
GPU torch.Generator sampling, draft tree + ONE batched target forward over
depth-L leaves) but threads the TARGET KV cache across blocks AND within the
batched verify forward.  Draft side remains cache-free for simplicity.

Cache convention:
- At the start of block, `target_past_key_values` covers [0, len(input_ids)-1).
- We feed batch_ids[:, cached_n:] of shape (B, root_len + L - cached_n) to
  the target -- only the new tokens since the cache was last filled.
- After forward, cache covers [0, root_len + L) per batch row.
- We select the alive row (the leaf row containing the realized path) and
  truncate to length (root_len + accepted_count), exposing the next block's
  initial cache covering [0, new_input_len - 1).
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
import math
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import FloatTensor, LongTensor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "MPFR_spec"))

from mpfr_direct_optimized import (
    ContextKey,
    DraftTree,
    MPFRBlock,
    _batch_from_contexts,
    _context_key,
    _model_device,
    _normalize_logprobs_from_processed_logits,
    _temperature_for_draft,
    _temperature_for_target,
    _top_k,
    _top_p,
    process_logits_exact,
)

from accuwm.multi_draft_utils import (
    _gather_cache_rows,
    _repeat_cache,
    _select_cache_row,
    ms_pfr_tokens_from_batched_sparse_logprobs,
    ms_pfr_tokens_from_batched_sparse_labels,
    ms_pfr_tokens_from_batched_sparse_no_cumsum,
    ms_pfr_tokens_from_batched_sparse_labels_no_cumsum,
    ms_pfr_tokens_from_sparse_logprobs,
    ms_pfr_tokens_from_logprobs,
)
from accuwm.pfr import PFRSourceFactory, SharedPFRSource
from accuwm.utils import cache_len


_CONTEXT_LABEL_PREFIX = b"MPFR_DIRECT_CLOCK_V1"


def _token_bytes(token: int) -> bytes:
    return int(token).to_bytes(8, "big", signed=True)


def _context_label(context: ContextKey) -> bytes:
    """Per-context bytes label fed to SharedPFRSource.  Mirrors the
    per-context blake2b seed in the original mpfr_direct_optimized."""
    return _CONTEXT_LABEL_PREFIX + b"".join(_token_bytes(t) for t in context)


def _gpu_source_for_context(factory: PFRSourceFactory, context: ContextKey) -> SharedPFRSource:
    return factory.build(_context_label(context))


def _env_int_list(name: str) -> List[int]:
    raw = os.getenv(name, "").strip()
    if not raw:
        return []
    values: List[int] = []
    for part in raw.replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        values.append(int(part))
    return values


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return float(default)
    return float(raw)


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return int(default)
    return int(raw)


def _env_is_set(name: str) -> bool:
    raw = os.getenv(name)
    return raw is not None and raw.strip() != ""


def _depth_budget_cap(depth: int, num_drafts: int, *, caps_env: str, decay_env: str) -> int:
    caps = _env_int_list(caps_env)
    if caps:
        idx = min(max(int(depth) - 1, 0), len(caps) - 1)
        return max(1, int(caps[idx]))
    decay = max(0.0, _env_float(decay_env, 0.75))
    cap = int(math.ceil(float(num_drafts) * (decay ** max(int(depth) - 1, 0))))
    return max(1, cap)


def _row_confidence_from_logprobs(
    *,
    active_logprobs: Optional[FloatTensor],
    logprobs: Optional[FloatTensor],
) -> Optional[List[float]]:
    if active_logprobs is not None:
        probs = active_logprobs.detach().float().exp()
        return [float(x) for x in probs.max(dim=-1).values.detach().cpu().tolist()]
    if logprobs is not None:
        probs = logprobs.detach().float().exp()
        return [float(x) for x in probs.max(dim=-1).values.detach().cpu().tolist()]
    return None


def _allocate_frontier_budget(prev_mults: List[int], cap: int) -> List[int]:
    n_rows = len(prev_mults)
    if n_rows == 0:
        return []
    mults = [max(1, int(m)) for m in prev_mults]
    total = sum(mults)
    cap = max(n_rows, int(cap))
    if cap >= total:
        return mults
    out = [1 for _ in mults]
    remaining = cap - n_rows
    order = sorted(range(n_rows), key=lambda i: mults[i], reverse=True)
    while remaining > 0:
        changed = False
        for idx in order:
            if remaining <= 0:
                break
            if out[idx] < mults[idx]:
                out[idx] += 1
                remaining -= 1
                changed = True
        if not changed:
            break
    return out


def _value_frontier_cap(depth: int, prev_mults: List[int]) -> int:
    caps = _env_int_list("MPFR_BUDGET_VALUE_CAPS")
    if caps:
        idx = min(max(int(depth) - 1, 0), len(caps) - 1)
        return int(caps[idx])
    base = [max(1, int(m)) for m in prev_mults]
    n_rows = len(base)
    total = sum(base)
    if total <= n_rows:
        return total

    use_eta_schedule = (
        _env_is_set("MPFR_BUDGET_VALUE_ETA_MAX")
        or _env_is_set("MPFR_BUDGET_VALUE_ETA_MIN")
        or _env_is_set("MPFR_BUDGET_VALUE_ETA_DECAY")
    )
    if use_eta_schedule:
        eta_max = min(max(_env_float("MPFR_BUDGET_VALUE_ETA_MAX", 1.0), 0.0), 1.0)
        eta_min = min(max(_env_float("MPFR_BUDGET_VALUE_ETA_MIN", 0.65), 0.0), 1.0)
        if eta_min > eta_max:
            eta_min, eta_max = eta_max, eta_min
        decay = max(_env_float("MPFR_BUDGET_VALUE_ETA_DECAY", 0.35), 0.0)
        eta = eta_min + (eta_max - eta_min) * math.exp(
            -decay * max(int(depth) - 1, 0)
        )
        cap = n_rows + int(math.ceil(eta * float(total - n_rows)))
        min_cap = _env_int("MPFR_BUDGET_VALUE_MIN_CAP", n_rows)
        max_cap = _env_int("MPFR_BUDGET_VALUE_MAX_CAP", total)
        return max(n_rows, min(max_cap, max(min_cap, cap)))

    keep_frac = min(max(_env_float("MPFR_BUDGET_VALUE_KEEP_FRAC", 0.75), 0.0), 1.0)
    cap = n_rows + int(math.ceil(float(total - n_rows) * keep_frac))
    min_cap = _env_int("MPFR_BUDGET_VALUE_MIN_CAP", n_rows)
    max_cap = _env_int("MPFR_BUDGET_VALUE_MAX_CAP", total)
    return max(n_rows, min(max_cap, max(min_cap, cap)))


def _allocate_value_frontier_budget(
    prev_mults: List[int],
    cap: int,
    *,
    active_logprobs: Optional[FloatTensor],
    logprobs: Optional[FloatTensor],
) -> List[int]:
    n_rows = len(prev_mults)
    if n_rows == 0:
        return []
    base = [max(1, int(m)) for m in prev_mults]
    total = sum(base)
    cap = max(n_rows, min(int(cap), total))
    if cap >= total:
        return base

    confs = _row_confidence_from_logprobs(
        active_logprobs=active_logprobs,
        logprobs=logprobs,
    )
    if confs is None:
        confs = [1.0 for _ in base]
    conf_weight = _env_float("MPFR_BUDGET_VALUE_CONF_WEIGHT", 1.0)
    mult_weight = _env_float("MPFR_BUDGET_VALUE_MULT_WEIGHT", 0.35)
    decay = max(_env_float("MPFR_BUDGET_VALUE_DECAY", 0.50), 0.0)
    values = [
        max(float(conf), 1e-6) ** conf_weight
        * (math.log1p(float(mult)) ** mult_weight)
        for conf, mult in zip(confs, base)
    ]

    out = [1 for _ in base]
    remaining = cap - n_rows
    while remaining > 0:
        best_idx = -1
        best_score = -1.0
        for idx, mult in enumerate(base):
            if out[idx] >= mult:
                continue
            marginal = values[idx] / (float(out[idx] + 1) ** decay)
            if marginal > best_score:
                best_score = marginal
                best_idx = idx
        if best_idx < 0:
            break
        out[best_idx] += 1
        remaining -= 1
    return out


def _row_prob_lists(
    *,
    active_logprobs: Optional[FloatTensor],
    logprobs: Optional[FloatTensor],
) -> List[List[float]]:
    if active_logprobs is not None:
        rows = active_logprobs.detach().float().exp().cpu().tolist()
        return [[float(max(p, 0.0)) for p in row] for row in rows]
    if logprobs is not None:
        rows = logprobs.detach().float().exp().cpu().tolist()
        return [[float(max(p, 0.0)) for p in row if p > 0.0] for row in rows]
    return []


def _rate_frontier_cap(depth: int, prev_mults: List[int]) -> int:
    caps = _env_int_list("MPFR_BUDGET_RATE_CAPS")
    if not caps:
        caps = _env_int_list("MPFR_BUDGET_VALUE_CAPS")
    if caps:
        idx = min(max(int(depth) - 1, 0), len(caps) - 1)
        return int(caps[idx])
    base = [max(1, int(m)) for m in prev_mults]
    n_rows = len(base)
    total = sum(base)
    keep_frac = min(max(_env_float("MPFR_BUDGET_RATE_KEEP_FRAC", 0.75), 0.0), 1.0)
    cap = n_rows + int(math.ceil(float(max(total - n_rows, 0)) * keep_frac))
    min_cap = _env_int("MPFR_BUDGET_RATE_MIN_CAP", n_rows)
    max_cap = _env_int("MPFR_BUDGET_RATE_MAX_CAP", total)
    return max(n_rows, min(max_cap, max(min_cap, cap)))


def _rate_gain_cost_for_row(
    probs: List[float],
    k: int,
    *,
    arrival_cost: float,
    node_cost: float,
    leaf_cost: float,
    remaining_depth: int,
) -> Tuple[float, float]:
    if not probs:
        return 1e-9, arrival_cost + node_cost
    gain = 0.0
    new_unique = 0.0
    for p in probs:
        if p <= 0.0:
            continue
        miss = (1.0 - p) ** max(int(k), 0)
        # Expected target-mass coverage gain under q ~= draft p.
        gain += (p * p) * miss
        # Expected increase in unique child count.
        new_unique += p * miss
    future_leaf_factor = max(int(remaining_depth), 0)
    cost = (
        max(arrival_cost, 0.0)
        + max(node_cost, 0.0) * new_unique
        + max(leaf_cost, 0.0) * new_unique * future_leaf_factor
    )
    return max(gain, 1e-12), max(cost, 1e-9)


def _allocate_rate_frontier_budget(
    prev_mults: List[int],
    cap: int,
    *,
    active_logprobs: Optional[FloatTensor],
    logprobs: Optional[FloatTensor],
    reach_scores: Optional[List[float]],
    lookahead_remaining: int,
) -> List[int]:
    n_rows = len(prev_mults)
    if n_rows == 0:
        return []
    base = [max(1, int(m)) for m in prev_mults]
    total = sum(base)
    cap = max(n_rows, min(int(cap), total))
    if cap >= total:
        return base

    prob_rows = _row_prob_lists(
        active_logprobs=active_logprobs,
        logprobs=logprobs,
    )
    if len(prob_rows) != n_rows:
        prob_rows = [[] for _ in base]
    if reach_scores is None or len(reach_scores) != n_rows:
        reach_scores = [1.0 for _ in base]

    arrival_cost = _env_float("MPFR_BUDGET_RATE_ARRIVAL_COST", 0.05)
    node_cost = _env_float("MPFR_BUDGET_RATE_NODE_COST", 1.0)
    leaf_cost = _env_float("MPFR_BUDGET_RATE_LEAF_COST", 0.15)
    reach_power = _env_float("MPFR_BUDGET_RATE_REACH_POWER", 1.0)
    mult_power = _env_float("MPFR_BUDGET_RATE_MULT_POWER", 0.0)
    out = [1 for _ in base]
    remaining = cap - n_rows

    while remaining > 0:
        best_idx = -1
        best_score = -1.0
        for idx, mult in enumerate(base):
            if out[idx] >= mult:
                continue
            gain, cost = _rate_gain_cost_for_row(
                prob_rows[idx],
                out[idx],
                arrival_cost=arrival_cost,
                node_cost=node_cost,
                leaf_cost=leaf_cost,
                remaining_depth=lookahead_remaining,
            )
            reach = max(float(reach_scores[idx]), 1e-9) ** reach_power
            mult_bonus = math.log1p(float(mult)) ** mult_power if mult_power != 0.0 else 1.0
            score = reach * mult_bonus * gain / cost
            if score > best_score:
                best_score = score
                best_idx = idx
        if best_idx < 0:
            break
        out[best_idx] += 1
        remaining -= 1
    return out


def _budget_sample_multiplicities(
    *,
    depth: int,
    lookahead: int,
    num_drafts: int,
    prev_mults: List[int],
    active_logprobs: Optional[FloatTensor],
    logprobs: Optional[FloatTensor],
    reach_scores: Optional[List[float]] = None,
) -> List[int]:
    policy = os.getenv("MPFR_BUDGET_POLICY", "fixed").strip().lower()
    if policy in {"", "none", "fixed", "default"}:
        return [max(1, int(m)) for m in prev_mults]

    base = [max(1, int(m)) for m in prev_mults]
    if policy in {"depth_decay", "depth", "decay"}:
        cap = _depth_budget_cap(
            depth,
            num_drafts,
            caps_env="MPFR_BUDGET_DEPTH_CAPS",
            decay_env="MPFR_BUDGET_DEPTH_DECAY",
        )
        return [max(1, min(int(m), cap)) for m in base]

    if policy in {"frontier_cap", "frontier", "total_cap"}:
        caps = _env_int_list("MPFR_BUDGET_FRONTIER_CAPS")
        if caps:
            idx = min(max(int(depth) - 1, 0), len(caps) - 1)
            cap = int(caps[idx])
        else:
            cap = _env_int("MPFR_BUDGET_FRONTIER_CAP", int(num_drafts))
        return _allocate_frontier_budget(base, cap)

    if policy in {"value_frontier", "value", "score_frontier"}:
        cap = _value_frontier_cap(depth, base)
        return _allocate_value_frontier_budget(
            base,
            cap,
            active_logprobs=active_logprobs,
            logprobs=logprobs,
        )

    if policy in {"rate_frontier", "rate", "ratio_frontier", "token_rate"}:
        cap = _rate_frontier_cap(depth, base)
        return _allocate_rate_frontier_budget(
            base,
            cap,
            active_logprobs=active_logprobs,
            logprobs=logprobs,
            reach_scores=reach_scores,
            lookahead_remaining=max(int(lookahead) - int(depth), 0),
        )

    if policy in {"entropy_adaptive", "confidence", "conf"}:
        confs = _row_confidence_from_logprobs(
            active_logprobs=active_logprobs,
            logprobs=logprobs,
        )
        if confs is None:
            return base
        low = _env_float("MPFR_BUDGET_CONF_LOW", 0.20)
        high = _env_float("MPFR_BUDGET_CONF_HIGH", 0.45)
        low_frac = _env_float("MPFR_BUDGET_LOW_FRAC", 0.50)
        mid_frac = _env_float("MPFR_BUDGET_MID_FRAC", 0.75)
        high_frac = _env_float("MPFR_BUDGET_HIGH_FRAC", 1.00)
        out: List[int] = []
        for mult, conf in zip(base, confs):
            if conf >= high:
                frac = high_frac
            elif conf >= low:
                frac = mid_frac
            else:
                frac = low_frac
            out.append(max(1, min(mult, int(math.ceil(float(mult) * frac)))))
        return out

    if policy in {"depth_entropy", "entropy_depth", "decay_conf"}:
        depth_cap = _depth_budget_cap(
            depth,
            num_drafts,
            caps_env="MPFR_BUDGET_DEPTH_CAPS",
            decay_env="MPFR_BUDGET_DEPTH_DECAY",
        )
        capped = [max(1, min(int(m), depth_cap)) for m in base]
        confs = _row_confidence_from_logprobs(
            active_logprobs=active_logprobs,
            logprobs=logprobs,
        )
        if confs is None:
            return capped
        low = _env_float("MPFR_BUDGET_CONF_LOW", 0.20)
        mid_frac = _env_float("MPFR_BUDGET_MID_FRAC", 0.75)
        low_frac = _env_float("MPFR_BUDGET_LOW_FRAC", 0.50)
        out = []
        for mult, conf in zip(capped, confs):
            frac = 1.0 if conf >= low else low_frac
            if conf >= low and conf < _env_float("MPFR_BUDGET_CONF_HIGH", 0.45):
                frac = mid_frac
            out.append(max(1, min(mult, int(math.ceil(float(mult) * frac)))))
        return out

    return base


def _make_source_cache(factory: PFRSourceFactory):
    """Per-block cache that memoises (label bytes, SharedPFRSource) per context.
    Same context can appear at multiple depths within a tree; the cache lets us
    pay the prefix byte-serialisation + sha256 cost once per unique context.
    Output bytes downstream are unchanged because ``factory.build(label).seed()``
    is a deterministic function of (label, private_key)."""
    cache: Dict[ContextKey, SharedPFRSource] = {}

    def get(context: ContextKey) -> SharedPFRSource:
        src = cache.get(context)
        if src is None:
            src = factory.build(_context_label(context))
            cache[context] = src
        return src

    return get


class _IncrementalSourceCache:
    """Per-block source cache with incremental MPFR_DIRECT labels.

    The old source cache serialized the full context tuple every time a new
    context needed a PFR source.  For long prompts this repeats hundreds of
    token-to-bytes conversions per block.  Inside one draft tree every child
    context is exactly ``parent + (token,)``, so its label bytes are the
    parent's label plus the 8-byte token suffix.
    """

    def __init__(self, factory: PFRSourceFactory, root: ContextKey):
        self.factory = factory
        self.label_by_context: Dict[ContextKey, bytes] = {
            root: _context_label(root)
        }
        self.source_by_context: Dict[ContextKey, SharedPFRSource] = {}

    def remember_child(self, parent: ContextKey, token: int, child: ContextKey) -> None:
        if child in self.label_by_context:
            return
        parent_label = self.label_by_context.get(parent)
        if parent_label is None:
            parent_label = _context_label(parent)
            self.label_by_context[parent] = parent_label
        self.label_by_context[child] = parent_label + _token_bytes(token)

    def source(self, context: ContextKey) -> SharedPFRSource:
        src = self.source_by_context.get(context)
        if src is None:
            label = self.label_by_context.get(context)
            if label is None:
                label = _context_label(context)
                self.label_by_context[context] = label
            src = self.factory.build(label)
            self.source_by_context[context] = src
        return src


class _LazyDraftPastByContext:
    """Map-like lazy selector for draft KV cache rows.

    The generator only needs one draft cache for the next block: the realized
    prefix, or its deepest cached parent.  Eagerly materializing a selected
    1-row KV cache for every context in the draft tree spends Python/tree_map
    work on rows that are almost always discarded.  This object preserves the
    existing ``.get(context)`` call site while delaying row selection until the
    verifier has identified the realized context.
    """

    def __init__(self):
        self._entries: Dict[ContextKey, Tuple[Any, int]] = {}

    def add(self, context: ContextKey, cache: Any, row: int) -> None:
        self._entries[context] = (cache, int(row))

    def get(self, context: ContextKey, default: Any = None) -> Any:
        entry = self._entries.get(context)
        if entry is None:
            return default
        cache, row = entry
        return _select_cache_row(cache, row)


@dataclass
class ArrayDraftTree:
    leaves: List[ContextKey]
    leaf_token_ids: LongTensor
    token_ids_by_level: List[List[int]]
    parent_rows_by_level: List[List[int]]
    labels_by_level: List[List[bytes]]
    draft_sets_by_depth: List[List[set[int]]]
    child_row_by_depth: List[List[Dict[int, int]]]
    child_tokens_by_depth: List[LongTensor]
    child_rows_by_depth: List[LongTensor]
    child_counts_by_depth: List[LongTensor]
    first_leaf_by_depth: List[List[int]]
    cache_by_depth: List[Any]
    draft_tree_size: int
    draft_forward_calls: int


def _group_path_rows(labels: List[bytes]) -> Tuple[List[int], List[bytes], List[List[int]]]:
    seen: Dict[bytes, int] = {}
    rep_rows: List[int] = []
    group_labels: List[bytes] = []
    groups: List[List[int]] = []
    for row, label in enumerate(labels):
        group_idx = seen.get(label)
        if group_idx is None:
            group_idx = len(groups)
            seen[label] = group_idx
            rep_rows.append(row)
            group_labels.append(label)
            groups.append([])
        groups[group_idx].append(row)
    return rep_rows, group_labels, groups


def _sample_grouped_path_tokens(
    *,
    active_logprobs: Optional[FloatTensor],
    active_token_ids: Optional[LongTensor],
    logprobs: Optional[FloatTensor],
    rep_rows: List[int],
    group_labels: List[bytes],
    group_sizes: List[int],
    source_factory: PFRSourceFactory,
    device,
    full_vocab_size: int,
    generator: torch.Generator,
) -> List[List[int]]:
    if not group_sizes:
        return []
    use_label_sampler = hasattr(source_factory, "private_key")
    if active_logprobs is not None and active_token_ids is not None:
        idx = torch.tensor(rep_rows, device=active_logprobs.device, dtype=torch.long)
        row_logprobs = active_logprobs.index_select(0, idx)
        row_token_ids = active_token_ids.index_select(0, idx)
        if use_label_sampler:
            sampled = ms_pfr_tokens_from_batched_sparse_labels(
                row_logprobs,
                row_token_ids,
                labels=group_labels,
                private_key=source_factory.private_key,
                num_samples_per_row=group_sizes,
                device=device,
                full_vocab_size=full_vocab_size,
                generator=generator,
            )
        else:
            sampled = ms_pfr_tokens_from_batched_sparse_logprobs(
                row_logprobs,
                row_token_ids,
                sources=[source_factory.build(label) for label in group_labels],
                num_samples_per_row=group_sizes,
                device=device,
                full_vocab_size=full_vocab_size,
                generator=generator,
            )
        sampled_cpu = sampled.detach().cpu().tolist()
        return [
            [int(tok) for tok in sampled_cpu[row][: int(group_sizes[row])]]
            for row in range(len(group_sizes))
        ]

    if logprobs is None:
        raise RuntimeError("path sampler needs either sparse or dense logprobs")
    out: List[List[int]] = []
    for row, label, count in zip(rep_rows, group_labels, group_sizes):
        sampled = ms_pfr_tokens_from_logprobs(
            logprobs[row],
            source=source_factory.build(label),
            num_samples=int(count),
            device=device,
            generator=generator,
        )
        out.append([int(tok) for tok in sampled.detach().cpu().tolist()])
    return out


def _array_tree_from_path_tokens(
    *,
    root: ContextKey,
    path_tokens: List[List[int]],
    path_cache_by_prefix_len: List[Any],
    draft_device,
    draft_tree_size: int,
    draft_forward_calls: int,
) -> ArrayDraftTree:
    lookahead = len(path_tokens[0]) if path_tokens else 0
    token_ids_by_level: List[List[int]] = [[int(root[-1])]]
    parent_rows_by_level: List[List[int]] = [[]]
    labels_by_level: List[List[bytes]] = [[_context_label(root)]]
    draft_sets_by_depth: List[List[set[int]]] = []
    child_row_by_depth: List[List[Dict[int, int]]] = []
    child_tokens_by_depth: List[LongTensor] = []
    child_rows_by_depth: List[LongTensor] = []
    child_counts_by_depth: List[LongTensor] = []
    prefix_maps: List[Dict[Tuple[int, ...], int]] = [{(): 0}]
    rep_paths_by_level: List[List[int]] = [[0]]

    for depth in range(1, lookahead + 1):
        prev_tokens = token_ids_by_level[depth - 1]
        cur_map: Dict[Tuple[int, ...], int] = {}
        cur_tokens: List[int] = []
        cur_parent_rows: List[int] = []
        cur_labels: List[bytes] = []
        cur_rep_paths: List[int] = []
        child_maps: List[Dict[int, int]] = [dict() for _ in prev_tokens]
        draft_sets: List[set[int]] = [set() for _ in prev_tokens]

        for path_row, tokens in enumerate(path_tokens):
            parent_suffix = tuple(int(t) for t in tokens[: depth - 1])
            token = int(tokens[depth - 1])
            suffix = parent_suffix + (token,)
            parent_row = int(prefix_maps[depth - 1][parent_suffix])
            row = cur_map.get(suffix)
            if row is None:
                row = len(cur_tokens)
                cur_map[suffix] = row
                cur_tokens.append(token)
                cur_parent_rows.append(parent_row)
                cur_labels.append(labels_by_level[depth - 1][parent_row] + _token_bytes(token))
                cur_rep_paths.append(path_row)
            child_maps[parent_row][token] = row
            draft_sets[parent_row].add(token)

        prefix_maps.append(cur_map)
        token_ids_by_level.append(cur_tokens)
        parent_rows_by_level.append(cur_parent_rows)
        labels_by_level.append(cur_labels)
        rep_paths_by_level.append(cur_rep_paths)
        draft_sets_by_depth.append(draft_sets)
        child_row_by_depth.append(child_maps)
        child_tokens_by_depth.append(torch.empty((0, 0), dtype=torch.long))
        child_rows_by_depth.append(torch.empty((0, 0), dtype=torch.long))
        child_counts_by_depth.append(torch.empty((0,), dtype=torch.long))

    if os.getenv("MPFR_PATH_UNIQUE_LEAVES", "0") != "0":
        leaf_suffixes = [list(suffix) for suffix in prefix_maps[lookahead].keys()]
    else:
        leaf_suffixes = [[int(t) for t in row] for row in path_tokens]
    leaf_token_ids = (
        torch.tensor(leaf_suffixes, device=draft_device, dtype=torch.long)
        if leaf_suffixes
        else torch.empty((0, 0), device=draft_device, dtype=torch.long)
    )

    first_leaf_by_depth: List[List[int]] = [
        [-1 for _ in token_ids] for token_ids in token_ids_by_level
    ]
    for leaf_row, suffix in enumerate(leaf_suffixes):
        first_leaf_by_depth[0][0] = 0
        for depth in range(1, min(len(suffix), lookahead) + 1):
            row = prefix_maps[depth].get(tuple(int(t) for t in suffix[:depth]))
            if row is not None and first_leaf_by_depth[depth][row] < 0:
                first_leaf_by_depth[depth][row] = int(leaf_row)

    cache_by_depth: List[Any] = []
    if path_cache_by_prefix_len:
        cache_by_depth.append(path_cache_by_prefix_len[0])
    for depth in range(1, lookahead):
        cache = path_cache_by_prefix_len[depth] if depth < len(path_cache_by_prefix_len) else None
        if cache is None:
            cache_by_depth.append(None)
            continue
        reps = torch.tensor(
            rep_paths_by_level[depth],
            device=draft_device,
            dtype=torch.long,
        )
        cache_by_depth.append(_gather_cache_rows(cache, reps))

    leaves: List[ContextKey] = []
    if os.getenv("MPFR_ARRAY_MATERIALIZE_LEAVES", "0") != "0":
        leaves = [root + tuple(int(t) for t in suffix) for suffix in leaf_suffixes]

    return ArrayDraftTree(
        leaves=leaves,
        leaf_token_ids=leaf_token_ids,
        token_ids_by_level=token_ids_by_level,
        parent_rows_by_level=parent_rows_by_level,
        labels_by_level=labels_by_level,
        draft_sets_by_depth=draft_sets_by_depth,
        child_row_by_depth=child_row_by_depth,
        child_tokens_by_depth=child_tokens_by_depth,
        child_rows_by_depth=child_rows_by_depth,
        child_counts_by_depth=child_counts_by_depth,
        first_leaf_by_depth=first_leaf_by_depth,
        cache_by_depth=cache_by_depth,
        draft_tree_size=draft_tree_size,
        draft_forward_calls=draft_forward_calls,
    )


@torch.no_grad()
def build_path_draft_tree_array_torchgen(
    *,
    ref_model,
    root: ContextKey,
    lookahead: int,
    num_drafts: int,
    source_factory: PFRSourceFactory,
    process_logits_kwargs: Optional[Dict[str, Any]],
    max_vocab_size: Optional[int],
    past_key_values: Any = None,
) -> ArrayDraftTree:
    """Generate a fixed-width path proposal, then expose it as ArrayDraftTree.

    This keeps B path rows at every draft depth.  Duplicate prefixes are allowed
    and are assigned distinct renewal arrivals by grouping labels before PFR
    sampling.  The resulting verifier structure is still prefix-aware, but the
    proposal generation shape is rectangular.
    """
    if lookahead <= 0:
        raise ValueError("lookahead must be positive")
    if num_drafts <= 0:
        raise ValueError("num_drafts must be positive")

    draft_device = _model_device(ref_model)
    draft_temp = _temperature_for_draft(process_logits_kwargs)
    top_k = _top_k(process_logits_kwargs)
    top_p = _top_p(process_logits_kwargs)
    cached_n = cache_len(past_key_values)
    shared_gen = torch.Generator(device=draft_device)

    path_tokens = [[0 for _ in range(lookahead)] for _ in range(num_drafts)]
    path_labels = [_context_label(root) for _ in range(num_drafts)]
    path_cache_by_prefix_len: List[Any] = [None for _ in range(lookahead)]
    level_cache: Any = None
    draft_tree_size = 0
    draft_forward_calls = 0

    for depth in range(1, lookahead + 1):
        if depth == 1:
            batch_ids = _batch_from_contexts([root], draft_device)
            if cached_n > 0:
                batch_past = _repeat_cache(past_key_values, 1)
                input_tokens = batch_ids[:, cached_n:]
            else:
                batch_past = None
                input_tokens = batch_ids
        else:
            if depth == 2:
                batch_past = _repeat_cache(path_cache_by_prefix_len[0], num_drafts)
            else:
                batch_past = level_cache
            input_tokens = torch.tensor(
                [path_tokens[row][depth - 2] for row in range(num_drafts)],
                device=draft_device,
                dtype=torch.long,
            ).view(num_drafts, 1)

        out = ref_model(
            input_ids=input_tokens,
            past_key_values=batch_past,
            use_cache=True,
            return_dict=True,
            output_attentions=False,
            output_hidden_states=False,
        )
        level_cache = out.past_key_values
        draft_forward_calls += 1
        draft_tree_size += 1 if depth == 1 else int(num_drafts)
        path_cache_by_prefix_len[depth - 1] = level_cache

        logits = out.logits[:, -1, :]
        if max_vocab_size is not None and max_vocab_size < logits.shape[-1]:
            logits = logits[..., :max_vocab_size]
        use_sparse_support = (
            top_k is not None
            and int(top_k) > 0
            and int(top_k) < int(logits.shape[-1])
        )
        if use_sparse_support:
            active_logits, active_token_ids = torch.topk(
                logits, int(top_k), dim=-1, sorted=False
            )
            temp = draft_temp
            if not torch.is_tensor(temp):
                temp = torch.tensor(float(temp), device=logits.device, dtype=logits.dtype)
            else:
                temp = temp.to(device=logits.device, dtype=logits.dtype)
            active_logprobs = F.log_softmax((active_logits / temp).float(), dim=-1)
            logprobs = None
            full_vocab_size = int(logits.shape[-1])
        else:
            processed = process_logits_exact(
                logits, temperature=draft_temp, top_k=top_k, top_p=top_p
            )
            logprobs = _normalize_logprobs_from_processed_logits(processed)
            active_logprobs = None
            active_token_ids = None
            full_vocab_size = int(logits.shape[-1])

        if depth == 1:
            rep_rows = [0]
            group_labels = [_context_label(root)]
            groups = [list(range(num_drafts))]
        else:
            rep_rows, group_labels, groups = _group_path_rows(path_labels)
        group_sizes = [len(group) for group in groups]
        grouped_tokens = _sample_grouped_path_tokens(
            active_logprobs=active_logprobs,
            active_token_ids=active_token_ids,
            logprobs=logprobs,
            rep_rows=rep_rows,
            group_labels=group_labels,
            group_sizes=group_sizes,
            source_factory=source_factory,
            device=draft_device,
            full_vocab_size=full_vocab_size,
            generator=shared_gen,
        )

        next_labels = list(path_labels)
        for group, tokens in zip(groups, grouped_tokens):
            for offset, path_row in enumerate(group):
                token = int(tokens[offset])
                path_tokens[path_row][depth - 1] = token
                next_labels[path_row] = path_labels[path_row] + _token_bytes(token)
        path_labels = next_labels

    return _array_tree_from_path_tokens(
        root=root,
        path_tokens=path_tokens,
        path_cache_by_prefix_len=path_cache_by_prefix_len,
        draft_device=draft_device,
        draft_tree_size=draft_tree_size,
        draft_forward_calls=draft_forward_calls,
    )


@torch.no_grad()
def build_draft_tree_torchgen(
    *,
    ref_model,
    root: ContextKey,
    lookahead: int,
    num_drafts: int,
    source_factory: PFRSourceFactory,
    process_logits_kwargs: Optional[Dict[str, Any]],
    max_vocab_size: Optional[int],
    past_key_values: Any = None,
) -> Tuple[DraftTree, Any]:
    """Build the multi-draft tree using the GPU torch.Generator MPFR primitive.
    Identical to mpfr_direct_optimized.build_draft_tree_direct except the
    sampler is ms_pfr_tokens_from_logprobs (GPU) instead of the CPU/blake2b
    direct_finite primitive.

    If ``past_key_values`` is provided (covering [0, cached_n)), only the
    suffix ``batch_ids[:, cached_n:]`` is fed to the draft model at each depth
    and the draft KV cache is threaded across depths.  A ``past_by_context``
    dict is returned mapping each prev-level context (depths 0..lookahead-1)
    to a 1-row cache covering that context's full length, suitable for cross-
    block reuse.
    """
    if lookahead <= 0:
        raise ValueError("lookahead must be positive")
    if num_drafts <= 0:
        raise ValueError("num_drafts must be positive")

    draft_device = _model_device(ref_model)
    draft_temp = _temperature_for_draft(process_logits_kwargs)
    top_k = _top_k(process_logits_kwargs)
    top_p = _top_p(process_logits_kwargs)

    levels: List[List[ContextKey]] = [[root]]
    parent_rows_by_level: List[List[int]] = [[]]
    multiplicities: Dict[ContextKey, int] = {root: int(num_drafts)}
    draft_sets: Dict[ContextKey, set[int]] = {}
    lazy_draft_cache = os.getenv("MPFR_LAZY_DRAFT_CACHE", "1") != "0"
    past_by_context: Any = (
        _LazyDraftPastByContext() if lazy_draft_cache else {}
    )
    draft_tree_size = 0
    draft_forward_calls = 0
    cached_n = cache_len(past_key_values)

    # B1+B2: reuse one torch.Generator across all per-row noise calls (saves
    # the per-call Generator alloc) and memoise SharedPFRSource per context
    # (saves redundant prefix byte-serialisation + sha256 hashing when the
    # same context appears at multiple depths).
    incremental_labels = os.getenv("MPFR_INCREMENTAL_LABEL_CACHE", "1") != "0"
    if incremental_labels:
        source_cache = _IncrementalSourceCache(source_factory, root)
        source_for = source_cache.source
    else:
        source_cache = None
        source_for = _make_source_cache(source_factory)
    shared_gen = torch.Generator(device=draft_device)

    # ``level_cache`` is the B-batched draft KV cache aligned with the current
    # ``prev_level``; depth d's forward grows it by 1 position to length
    # ``root_len + d - 1``.  This avoids re-encoding the ``[cached_n:]``
    # suffix at every depth (the previous implementation fed
    # ``batch_ids[:, cached_n:]`` of length d at depth d, doing
    # ``L(L+1)/2`` token-positions of work per block instead of ``L``).
    # Mirrors InvariantMultiDraftStrategy's incremental decode pattern.
    level_cache: Any = None  # set after depth-1 forward, reused at depth>=2

    for depth in range(1, lookahead + 1):
        prev_level = levels[depth - 1]
        if not prev_level:
            levels.append([])
            parent_rows_by_level.append([])
            break

        n_prev = len(prev_level)

        if depth == 1:
            # First depth: prev_level == [root]; need to encode the part of
            # the prompt not yet in the cross-block cache.
            batch_ids = _batch_from_contexts(prev_level, draft_device)
            if cached_n > 0:
                batch_past = _repeat_cache(past_key_values, n_prev)
                input_tokens = batch_ids[:, cached_n:]
            else:
                batch_past = None
                input_tokens = batch_ids
        else:
            # Depth >= 2: gather parent rows from the previous depth's
            # batched cache (length root_len + depth - 2) and feed only the
            # 1 new token per row.
            parent_rows = parent_rows_by_level[depth - 1]
            if len(parent_rows) != n_prev:
                raise RuntimeError(
                    f"parent row cache mismatch at depth {depth}: "
                    f"{len(parent_rows)} rows for {n_prev} contexts"
                )
            parent_idx = torch.tensor(
                parent_rows,
                device=draft_device,
                dtype=torch.long,
            )
            batch_past = _gather_cache_rows(level_cache, parent_idx)
            input_tokens = torch.tensor(
                [[int(context[-1])] for context in prev_level],
                device=draft_device,
                dtype=torch.long,
            )

        out = ref_model(
            input_ids=input_tokens,
            past_key_values=batch_past,
            use_cache=True,
            return_dict=True,
            output_attentions=False,
            output_hidden_states=False,
        )
        draft_forward_calls += 1
        draft_tree_size += len(prev_level)
        level_cache = out.past_key_values

        # Capture cache rows for cross-block reuse.
        if lazy_draft_cache:
            for row, context in enumerate(prev_level):
                past_by_context.add(context, level_cache, row)
        else:
            for row, context in enumerate(prev_level):
                past_by_context[context] = _select_cache_row(level_cache, row)

        logits = out.logits[:, -1, :]
        if max_vocab_size is not None and max_vocab_size < logits.shape[-1]:
            logits = logits[..., :max_vocab_size]
        use_sparse_support = (
            top_k is not None
            and int(top_k) > 0
            and int(top_k) < int(logits.shape[-1])
        )
        if use_sparse_support:
            active_logits, active_token_ids = torch.topk(
                logits, int(top_k), dim=-1, sorted=False
            )
            temp = draft_temp
            if not torch.is_tensor(temp):
                temp = torch.tensor(float(temp), device=logits.device, dtype=logits.dtype)
            else:
                temp = temp.to(device=logits.device, dtype=logits.dtype)
            active_logprobs = F.log_softmax((active_logits / temp).float(), dim=-1)
            full_vocab_size = int(logits.shape[-1])
            logprobs = None
        else:
            processed = process_logits_exact(
                logits, temperature=draft_temp, top_k=top_k, top_p=top_p
            )
            logprobs = _normalize_logprobs_from_processed_logits(processed)
            active_logprobs = None
            active_token_ids = None
            full_vocab_size = int(logits.shape[-1])

        next_level: List[ContextKey] = []
        next_parent_rows: List[int] = []
        seen_next: set[ContextKey] = set()

        # B1+B3: collect per-row token tensors on GPU, then sync ONCE per
        # depth.  Previous code did `.cpu().tolist()` per parent context,
        # which is a CUDA sync per row; on Qwen B=2/L=4 that's 30 syncs per
        # block.  We also reuse ``shared_gen`` so each ``ms_pfr_tokens_from_
        # logprobs`` call skips the per-call Generator allocation.
        per_row_tokens: List[torch.Tensor] = []
        per_row_mults: List[int] = []
        per_row_sources: List[SharedPFRSource] = []
        for row, context in enumerate(prev_level):
            mult = multiplicities[context]
            per_row_mults.append(mult)
            source = source_for(context)
            per_row_sources.append(source)
            if use_sparse_support and os.getenv("MPFR_BATCHED_SPARSE_SAMPLER", "1") != "0":
                continue
            if use_sparse_support:
                per_row_tokens.append(ms_pfr_tokens_from_sparse_logprobs(
                    active_logprobs[row],
                    active_token_ids[row],
                    source=source,
                    num_samples=mult,
                    device=draft_device,
                    full_vocab_size=full_vocab_size,
                    generator=shared_gen,
                ))
            else:
                per_row_tokens.append(ms_pfr_tokens_from_logprobs(
                    logprobs[row],
                    source=source,
                    num_samples=mult,
                    device=draft_device,
                    generator=shared_gen,
                ))

        if use_sparse_support and os.getenv("MPFR_BATCHED_SPARSE_SAMPLER", "1") != "0":
            sampled_tokens = ms_pfr_tokens_from_batched_sparse_logprobs(
                active_logprobs,
                active_token_ids,
                sources=per_row_sources,
                num_samples_per_row=per_row_mults,
                device=draft_device,
                full_vocab_size=full_vocab_size,
                generator=shared_gen,
            )
            sampled_rows = sampled_tokens.cpu().tolist()
            flat = [
                int(token)
                for row, mult in enumerate(per_row_mults)
                for token in sampled_rows[row][:mult]
            ]
        else:
            flat = (
                torch.cat(per_row_tokens).cpu().tolist()
                if per_row_tokens
                else []
            )
        offset = 0
        for row, context in enumerate(prev_level):
            mult = per_row_mults[row]
            row_tokens = flat[offset:offset + mult]
            offset += mult
            token_counts: Dict[int, int] = {}
            for t in row_tokens:
                token_counts[int(t)] = token_counts.get(int(t), 0) + 1

            draft_sets[context] = set(token_counts.keys())
            for token, count in token_counts.items():
                child = context + (int(token),)
                if incremental_labels:
                    source_cache.remember_child(context, int(token), child)
                multiplicities[child] = count
                if child not in seen_next:
                    next_level.append(child)
                    next_parent_rows.append(row)
                    seen_next.add(child)

        levels.append(next_level)
        parent_rows_by_level.append(next_parent_rows)

    tree = DraftTree(
        levels=levels,
        multiplicities=multiplicities,
        draft_sets=draft_sets,
        draft_tree_size=draft_tree_size,
        draft_forward_calls=draft_forward_calls,
    )
    return tree, past_by_context


@torch.no_grad()
def build_draft_tree_array_torchgen(
    *,
    ref_model,
    root: ContextKey,
    lookahead: int,
    num_drafts: int,
    source_factory: PFRSourceFactory,
    process_logits_kwargs: Optional[Dict[str, Any]],
    max_vocab_size: Optional[int],
    past_key_values: Any = None,
) -> ArrayDraftTree:
    """Array-first draft tree builder.

    This experimental path keeps the draft expansion hot loop keyed by row
    arrays/lists: parent row, last token, multiplicity, and incremental label
    bytes.  Python ``ContextKey`` tuples are materialized after draft expansion
    so the existing target verifier and cache handoff can stay unchanged.
    """
    proposal_mode = os.getenv("MPFR_PROPOSAL_MODE", "tree").strip().lower()
    if proposal_mode in {"path", "path_mpfr", "paths"}:
        return build_path_draft_tree_array_torchgen(
            ref_model=ref_model,
            root=root,
            lookahead=lookahead,
            num_drafts=num_drafts,
            source_factory=source_factory,
            process_logits_kwargs=process_logits_kwargs,
            max_vocab_size=max_vocab_size,
            past_key_values=past_key_values,
        )

    if lookahead <= 0:
        raise ValueError("lookahead must be positive")
    if num_drafts <= 0:
        raise ValueError("num_drafts must be positive")

    draft_device = _model_device(ref_model)
    draft_temp = _temperature_for_draft(process_logits_kwargs)
    top_k = _top_k(process_logits_kwargs)
    top_p = _top_p(process_logits_kwargs)
    cached_n = cache_len(past_key_values)

    token_ids_by_level: List[List[int]] = [[int(root[-1])]]
    parent_rows_by_level: List[List[int]] = [[]]
    mults_by_level: List[List[int]] = [[int(num_drafts)]]
    labels_by_level: List[List[bytes]] = [[_context_label(root)]]
    reach_scores_by_level: List[List[float]] = [[1.0]]
    draft_sets_by_depth: List[List[set[int]]] = []
    child_tokens_by_depth: List[LongTensor] = []
    child_rows_by_depth: List[LongTensor] = []
    child_counts_by_depth: List[LongTensor] = []
    cache_by_depth: List[Any] = []

    draft_tree_size = 0
    draft_forward_calls = 0
    shared_gen = torch.Generator(device=draft_device)
    level_cache: Any = None

    for depth in range(1, lookahead + 1):
        prev_tokens = token_ids_by_level[depth - 1]
        prev_labels = labels_by_level[depth - 1]
        prev_mults = mults_by_level[depth - 1]
        prev_reach_scores = reach_scores_by_level[depth - 1]
        n_prev = len(prev_tokens)
        if n_prev == 0:
            token_ids_by_level.append([])
            parent_rows_by_level.append([])
            mults_by_level.append([])
            labels_by_level.append([])
            reach_scores_by_level.append([])
            draft_sets_by_depth.append([])
            child_tokens_by_depth.append(torch.empty((0, 0), dtype=torch.long))
            child_rows_by_depth.append(torch.empty((0, 0), dtype=torch.long))
            child_counts_by_depth.append(torch.empty((0,), dtype=torch.long))
            cache_by_depth.append(None)
            break

        if depth == 1:
            batch_ids = _batch_from_contexts([root], draft_device)
            if cached_n > 0:
                batch_past = _repeat_cache(past_key_values, n_prev)
                input_tokens = batch_ids[:, cached_n:]
            else:
                batch_past = None
                input_tokens = batch_ids
        else:
            parent_rows = parent_rows_by_level[depth - 1]
            if len(parent_rows) != n_prev:
                raise RuntimeError(
                    f"array parent row mismatch at depth {depth}: "
                    f"{len(parent_rows)} rows for {n_prev} tokens"
                )
            parent_idx = torch.tensor(
                parent_rows,
                device=draft_device,
                dtype=torch.long,
            )
            batch_past = _gather_cache_rows(level_cache, parent_idx)
            input_tokens = torch.tensor(
                prev_tokens,
                device=draft_device,
                dtype=torch.long,
            ).view(n_prev, 1)

        out = ref_model(
            input_ids=input_tokens,
            past_key_values=batch_past,
            use_cache=True,
            return_dict=True,
            output_attentions=False,
            output_hidden_states=False,
        )
        draft_forward_calls += 1
        draft_tree_size += n_prev
        level_cache = out.past_key_values
        cache_by_depth.append(level_cache)

        logits = out.logits[:, -1, :]
        if max_vocab_size is not None and max_vocab_size < logits.shape[-1]:
            logits = logits[..., :max_vocab_size]
        use_sparse_support = (
            top_k is not None
            and int(top_k) > 0
            and int(top_k) < int(logits.shape[-1])
        )
        if use_sparse_support:
            active_logits, active_token_ids = torch.topk(
                logits, int(top_k), dim=-1, sorted=False
            )
            temp = draft_temp
            if not torch.is_tensor(temp):
                temp = torch.tensor(float(temp), device=logits.device, dtype=logits.dtype)
            else:
                temp = temp.to(device=logits.device, dtype=logits.dtype)
            active_logprobs = F.log_softmax((active_logits / temp).float(), dim=-1)
            logprobs = None
            full_vocab_size = int(logits.shape[-1])
        else:
            processed = process_logits_exact(
                logits, temperature=draft_temp, top_k=top_k, top_p=top_p
            )
            logprobs = _normalize_logprobs_from_processed_logits(processed)
            active_logprobs = None
            active_token_ids = None
            full_vocab_size = int(logits.shape[-1])

        sample_mults = _budget_sample_multiplicities(
            depth=depth,
            lookahead=lookahead,
            num_drafts=num_drafts,
            prev_mults=prev_mults,
            active_logprobs=active_logprobs,
            logprobs=logprobs,
            reach_scores=prev_reach_scores,
        )

        draft_sampler = os.getenv("MPFR_DRAFT_SAMPLER", "cumulative").strip().lower()
        if draft_sampler in {"default", "mpfr", "cumsum"}:
            draft_sampler = "cumulative"
        elif draft_sampler in {"rowwise", "rowwise_iid", "iid_pfr"}:
            draft_sampler = "rowwise_pfr"
        elif draft_sampler in {"global", "global_topb", "matrix", "matrix_topb"}:
            draft_sampler = "matrix_topb"
        use_batched_sparse = (
            use_sparse_support and os.getenv("MPFR_BATCHED_SPARSE_SAMPLER", "1") != "0"
        )
        use_label_sampler = hasattr(source_factory, "private_key")
        if (
            use_batched_sparse
            and use_label_sampler
            and draft_sampler in {"rowwise_pfr", "matrix_topb"}
        ):
            sampled_tokens = ms_pfr_tokens_from_batched_sparse_labels_no_cumsum(
                active_logprobs,
                active_token_ids,
                labels=prev_labels,
                private_key=source_factory.private_key,
                num_samples_per_row=sample_mults,
                device=draft_device,
                full_vocab_size=full_vocab_size,
                strategy=draft_sampler,
                generator=shared_gen,
            )
        elif (
            use_batched_sparse
            and draft_sampler in {"rowwise_pfr", "matrix_topb"}
        ):
            sources = [source_factory.build(label) for label in prev_labels]
            sampled_tokens = ms_pfr_tokens_from_batched_sparse_no_cumsum(
                active_logprobs,
                active_token_ids,
                sources=sources,
                num_samples_per_row=sample_mults,
                device=draft_device,
                full_vocab_size=full_vocab_size,
                strategy=draft_sampler,
                generator=shared_gen,
            )
        elif (
            use_batched_sparse
            and use_label_sampler
        ):
            sampled_tokens = ms_pfr_tokens_from_batched_sparse_labels(
                active_logprobs,
                active_token_ids,
                labels=prev_labels,
                private_key=source_factory.private_key,
                num_samples_per_row=sample_mults,
                device=draft_device,
                full_vocab_size=full_vocab_size,
                generator=shared_gen,
            )
        elif use_batched_sparse:
            sources = [source_factory.build(label) for label in prev_labels]
            sampled_tokens = ms_pfr_tokens_from_batched_sparse_logprobs(
                active_logprobs,
                active_token_ids,
                sources=sources,
                num_samples_per_row=sample_mults,
                device=draft_device,
                full_vocab_size=full_vocab_size,
                generator=shared_gen,
            )
        else:
            row_lists: List[List[int]] = []
            sources = [source_factory.build(label) for label in prev_labels]
            for row, (source, mult) in enumerate(zip(sources, sample_mults)):
                if use_sparse_support:
                    row_tokens = ms_pfr_tokens_from_sparse_logprobs(
                        active_logprobs[row],
                        active_token_ids[row],
                        source=source,
                        num_samples=mult,
                        device=draft_device,
                        full_vocab_size=full_vocab_size,
                        generator=shared_gen,
                    )
                else:
                    row_tokens = ms_pfr_tokens_from_logprobs(
                        logprobs[row],
                        source=source,
                        num_samples=mult,
                        device=draft_device,
                        generator=shared_gen,
                    )
                row_lists.append([int(t) for t in row_tokens.detach().cpu().tolist()])
            max_samples = max(int(m) for m in sample_mults)
            sampled_cpu = torch.full(
                (n_prev, max_samples),
                -1,
                dtype=torch.long,
            )
            for row, row_tokens in enumerate(row_lists):
                if row_tokens:
                    sampled_cpu[row, : len(row_tokens)] = torch.tensor(
                        row_tokens, dtype=torch.long
                    )

        if use_batched_sparse:
            sampled_cpu = sampled_tokens.detach().cpu().to(torch.long)

        use_tensor_bookkeeping = (
            os.getenv("MPFR_ARRAY_TENSOR_BOOKKEEPING", "0") != "0"
        )
        if not use_tensor_bookkeeping:
            sampled_rows = sampled_cpu.tolist()
            next_tokens: List[int] = []
            next_parent_rows: List[int] = []
            next_mults: List[int] = []
            next_labels: List[bytes] = []
            next_reach_scores: List[float] = []
            row_draft_sets: List[set[int]] = []
            for row, parent_label in enumerate(prev_labels):
                mult = int(sample_mults[row])
                parent_reach = (
                    float(prev_reach_scores[row])
                    if row < len(prev_reach_scores)
                    else 1.0
                )
                token_counts: Dict[int, int] = {}
                for token in sampled_rows[row][:mult]:
                    token = int(token)
                    token_counts[token] = token_counts.get(token, 0) + 1

                row_draft_sets.append(set(token_counts.keys()))
                for token, count in token_counts.items():
                    next_tokens.append(int(token))
                    next_parent_rows.append(row)
                    next_mults.append(int(count))
                    next_labels.append(parent_label + _token_bytes(token))
                    next_reach_scores.append(parent_reach * float(count) / float(max(mult, 1)))

            draft_sets_by_depth.append(row_draft_sets)
            child_tokens_by_depth.append(torch.empty((0, 0), dtype=torch.long))
            child_rows_by_depth.append(torch.empty((0, 0), dtype=torch.long))
            child_counts_by_depth.append(torch.empty((0,), dtype=torch.long))
            token_ids_by_level.append(next_tokens)
            parent_rows_by_level.append(next_parent_rows)
            mults_by_level.append(next_mults)
            labels_by_level.append(next_labels)
            reach_scores_by_level.append(next_reach_scores)
            continue

        sample_width = int(sampled_cpu.shape[1]) if sampled_cpu.dim() == 2 else 0
        if sample_width == 0:
            valid_sample_mask = torch.zeros((n_prev, 0), dtype=torch.bool)
        else:
            valid_sample_mask = (
                torch.arange(sample_width, dtype=torch.long).view(1, -1)
                < torch.tensor(sample_mults, dtype=torch.long).view(-1, 1)
            )
        sorted_sampled = torch.sort(
            torch.where(
                valid_sample_mask,
                sampled_cpu,
                torch.full_like(sampled_cpu, -1),
            ),
            dim=1,
        ).values.tolist()

        next_tokens: List[int] = []
        next_parent_rows: List[int] = []
        next_mults: List[int] = []
        next_labels: List[bytes] = []
        next_reach_scores: List[float] = []
        row_draft_sets: List[set[int]] = []
        row_child_tokens: List[List[int]] = []
        row_child_rows: List[List[int]] = []
        row_child_counts: List[int] = []
        build_py_lookup = os.getenv("MPFR_ARRAY_BUILD_PY_LOOKUP", "0") != "0"
        for row, parent_label in enumerate(prev_labels):
            parent_reach = (
                float(prev_reach_scores[row])
                if row < len(prev_reach_scores)
                else 1.0
            )
            unique_tokens: List[int] = []
            unique_counts: List[int] = []
            last_token: Optional[int] = None
            count = 0
            for token in sorted_sampled[row]:
                token = int(token)
                if token < 0:
                    continue
                if last_token is None:
                    last_token = token
                    count = 1
                elif token == last_token:
                    count += 1
                else:
                    unique_tokens.append(last_token)
                    unique_counts.append(count)
                    last_token = token
                    count = 1
            if last_token is not None:
                unique_tokens.append(last_token)
                unique_counts.append(count)

            row_child_tokens.append(unique_tokens)
            row_child_counts.append(len(unique_tokens))
            row_rows: List[int] = []
            if build_py_lookup:
                row_draft_sets.append(set(unique_tokens))
            else:
                row_draft_sets.append(set())
            for token, count in zip(unique_tokens, unique_counts):
                child_row = len(next_tokens)
                next_tokens.append(int(token))
                next_parent_rows.append(row)
                next_mults.append(int(count))
                next_labels.append(parent_label + _token_bytes(token))
                next_reach_scores.append(
                    parent_reach * float(count) / float(max(int(sample_mults[row]), 1))
                )
                row_rows.append(child_row)
            row_child_rows.append(row_rows)

        max_children = max(row_child_counts) if row_child_counts else 0
        if max_children > 0:
            padded_tokens = [
                toks + [-1] * (max_children - len(toks))
                for toks in row_child_tokens
            ]
            padded_rows = [
                rows + [-1] * (max_children - len(rows))
                for rows in row_child_rows
            ]
            child_tokens_by_depth.append(torch.tensor(padded_tokens, dtype=torch.long))
            child_rows_by_depth.append(torch.tensor(padded_rows, dtype=torch.long))
        else:
            child_tokens_by_depth.append(
                torch.empty((n_prev, 0), dtype=torch.long)
            )
            child_rows_by_depth.append(
                torch.empty((n_prev, 0), dtype=torch.long)
            )
        child_counts_by_depth.append(
            torch.tensor(row_child_counts, dtype=torch.long)
        )

        draft_sets_by_depth.append(row_draft_sets)
        token_ids_by_level.append(next_tokens)
        parent_rows_by_level.append(next_parent_rows)
        mults_by_level.append(next_mults)
        labels_by_level.append(next_labels)
        reach_scores_by_level.append(next_reach_scores)

    child_row_by_depth: List[List[Dict[int, int]]] = []
    if (
        os.getenv("MPFR_ARRAY_TENSOR_BOOKKEEPING", "0") == "0"
        or os.getenv("MPFR_ARRAY_BUILD_PY_LOOKUP", "0") != "0"
    ):
        for depth in range(1, len(token_ids_by_level)):
            parent_rows = parent_rows_by_level[depth]
            tokens = token_ids_by_level[depth]
            prev_len = len(token_ids_by_level[depth - 1])
            maps = [dict() for _ in range(prev_len)]
            for child_row, (parent_row, token) in enumerate(zip(parent_rows, tokens)):
                maps[int(parent_row)][int(token)] = int(child_row)
            child_row_by_depth.append(maps)

    leaf_depth = len(token_ids_by_level) - 1
    leaves: List[ContextKey] = []
    leaf_suffix_rows: List[List[int]] = []
    if leaf_depth == lookahead:
        for leaf_row in range(len(token_ids_by_level[leaf_depth])):
            row = leaf_row
            suffix: List[int] = []
            for depth in range(leaf_depth, 0, -1):
                suffix.append(int(token_ids_by_level[depth][row]))
                row = int(parent_rows_by_level[depth][row])
            suffix = list(reversed(suffix))
            leaf_suffix_rows.append(suffix)
            if os.getenv("MPFR_ARRAY_MATERIALIZE_LEAVES", "0") != "0":
                leaves.append(root + tuple(suffix))
    leaf_token_ids = (
        torch.tensor(leaf_suffix_rows, device=draft_device, dtype=torch.long)
        if leaf_suffix_rows
        else torch.empty((0, 0), device=draft_device, dtype=torch.long)
    )

    first_leaf_by_depth: List[List[int]] = [
        [-1 for _ in token_ids] for token_ids in token_ids_by_level
    ]
    if leaf_suffix_rows:
        first_leaf_by_depth[leaf_depth] = list(range(len(leaf_suffix_rows)))
        for depth in range(leaf_depth - 1, -1, -1):
            firsts = [-1 for _ in token_ids_by_level[depth]]
            child_firsts = first_leaf_by_depth[depth + 1]
            for child_row, parent_row in enumerate(parent_rows_by_level[depth + 1]):
                parent_row = int(parent_row)
                if firsts[parent_row] < 0:
                    firsts[parent_row] = int(child_firsts[child_row])
            first_leaf_by_depth[depth] = firsts

    return ArrayDraftTree(
        leaves=leaves,
        leaf_token_ids=leaf_token_ids,
        token_ids_by_level=token_ids_by_level,
        parent_rows_by_level=parent_rows_by_level,
        labels_by_level=labels_by_level,
        draft_sets_by_depth=draft_sets_by_depth,
        child_row_by_depth=child_row_by_depth,
        child_tokens_by_depth=child_tokens_by_depth,
        child_rows_by_depth=child_rows_by_depth,
        child_counts_by_depth=child_counts_by_depth,
        first_leaf_by_depth=first_leaf_by_depth,
        cache_by_depth=cache_by_depth,
        draft_tree_size=draft_tree_size,
        draft_forward_calls=draft_forward_calls,
    )


@dataclass
class MPFRCachedBlock:
    output_ids: LongTensor
    output_logprobs: FloatTensor
    accepted_count: int
    attempted_draft_tokens: int
    draft_tree_size: int
    target_context_count: int
    target_forward_calls: int
    draft_forward_calls: int
    got_eos: bool
    target_past_key_values: Any
    draft_past_key_values: Any = None


def _select_and_truncate_cache(cache: Any, batch_index: int, seq_len: int) -> Any:
    if cache is None:
        return None
    seq_len = max(int(seq_len), 0)
    if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        for i in range(len(cache.key_cache)):
            cache.key_cache[i] = (
                cache.key_cache[i][batch_index, :, :seq_len, :].unsqueeze(0).contiguous()
            )
            cache.value_cache[i] = (
                cache.value_cache[i][batch_index, :, :seq_len, :].unsqueeze(0).contiguous()
            )
        return cache
    selected = []
    for layer in cache:
        k, v = layer[:2]
        selected.append((
            k[batch_index, :, :seq_len, :].unsqueeze(0).contiguous(),
            v[batch_index, :, :seq_len, :].unsqueeze(0).contiguous(),
        ) + tuple(layer[2:]))
    return tuple(selected)


class _LazyTargetLogprobsByContext:
    """Compute target logprobs only for contexts visited by the sampled path."""

    def __init__(
        self,
        *,
        leaves: List[ContextKey],
        root_len: int,
        lookahead: int,
        cached_n: int,
        logits_all: FloatTensor,
        target_temp: Any,
        top_k: Optional[int],
        top_p: Optional[float],
    ):
        self.leaves = leaves
        self.root_len = int(root_len)
        self.lookahead = int(lookahead)
        self.cached_n = int(cached_n)
        self.logits_all = logits_all
        self.target_temp = target_temp
        self.top_k = top_k
        self.top_p = top_p
        self.logprobs_by_context: Dict[ContextKey, FloatTensor] = {}
        self.row_by_context: Dict[ContextKey, int] = {}

    def __len__(self) -> int:
        return len(self.logprobs_by_context)

    def _row_for_context(self, context: ContextKey) -> int:
        row = self.row_by_context.get(context)
        if row is not None:
            return row
        context_len = len(context)
        d = context_len - self.root_len
        if d < 0 or d > self.lookahead:
            raise KeyError(context)
        if d == 0:
            row = 0
        else:
            row = -1
            for idx, leaf in enumerate(self.leaves):
                if leaf[:context_len] == context:
                    row = idx
                    break
            if row < 0:
                raise KeyError(context)
        self.row_by_context[context] = row
        return row

    def __getitem__(self, context: ContextKey) -> FloatTensor:
        logprobs = self.logprobs_by_context.get(context)
        if logprobs is not None:
            return logprobs
        row = self._row_for_context(context)
        d = len(context) - self.root_len
        pos = self.root_len + d - 1 - self.cached_n
        if pos < 0:
            raise RuntimeError(
                f"output position {pos} is negative; cached_n={self.cached_n}, "
                f"root_len={self.root_len}, d={d}"
            )
        raw_logits = self.logits_all[row, pos, :]
        logprobs = _target_logprobs_from_raw_logits(
            raw_logits,
            temperature=self.target_temp,
            top_k=self.top_k,
            top_p=self.top_p,
        )
        self.logprobs_by_context[context] = logprobs
        return logprobs


class _LazyTargetLogprobsByArray:
    """Target logprobs keyed by array-tree depth/row instead of contexts."""

    def __init__(
        self,
        *,
        root_len: int,
        cached_n: int,
        logits_all: FloatTensor,
        first_leaf_by_depth: List[List[int]],
        target_temp: Any,
        top_k: Optional[int],
        top_p: Optional[float],
    ):
        self.root_len = int(root_len)
        self.cached_n = int(cached_n)
        self.logits_all = logits_all
        self.first_leaf_by_depth = first_leaf_by_depth
        self.target_temp = target_temp
        self.top_k = top_k
        self.top_p = top_p
        self.logprobs_by_row: Dict[Tuple[int, int], Any] = {}

    def __len__(self) -> int:
        return len(self.logprobs_by_row)

    def get(self, depth: int, row: int):
        key = (int(depth), int(row))
        logprobs = self.logprobs_by_row.get(key)
        if logprobs is not None:
            return logprobs
        depth = key[0]
        row = key[1]
        leaf_row = 0 if depth == 0 else int(self.first_leaf_by_depth[depth][row])
        if leaf_row < 0:
            raise KeyError(key)
        pos = self.root_len + depth - 1 - self.cached_n
        if pos < 0:
            raise RuntimeError(
                f"output position {pos} is negative; cached_n={self.cached_n}, "
                f"root_len={self.root_len}, depth={depth}"
            )
        raw_logits = self.logits_all[leaf_row, pos, :]
        logprobs = _target_logprobs_from_raw_logits(
            raw_logits,
            temperature=self.target_temp,
            top_k=self.top_k,
            top_p=self.top_p,
        )
        self.logprobs_by_row[key] = logprobs
        return logprobs


@dataclass
class _SparseTargetLogprobs:
    active_logprobs: FloatTensor
    active_token_ids: LongTensor
    full_vocab_size: int

    def dense(self) -> FloatTensor:
        out = torch.full(
            (int(self.full_vocab_size),),
            float("-inf"),
            device=self.active_logprobs.device,
            dtype=self.active_logprobs.dtype,
        )
        out.scatter_(0, self.active_token_ids.to(out.device), self.active_logprobs)
        return out


def _target_logprobs_from_raw_logits(
    raw_logits: FloatTensor,
    *,
    temperature: Any,
    top_k: Optional[int],
    top_p: Optional[float],
):
    del top_p
    use_sparse = (
        os.getenv("MPFR_SPARSE_TARGET_LOGPROBS", "1") != "0"
        and top_k is not None
        and int(top_k) > 0
        and int(top_k) < int(raw_logits.shape[-1])
    )
    if use_sparse:
        active_logits, active_token_ids = torch.topk(
            raw_logits, int(top_k), dim=-1, sorted=False
        )
        temp = temperature
        if not torch.is_tensor(temp):
            temp = torch.tensor(
                float(temp), device=raw_logits.device, dtype=raw_logits.dtype
            )
        else:
            temp = temp.to(device=raw_logits.device, dtype=raw_logits.dtype)
        active_logprobs = F.log_softmax((active_logits / temp).float(), dim=-1)
        return _SparseTargetLogprobs(
            active_logprobs=active_logprobs,
            active_token_ids=active_token_ids.to(torch.long),
            full_vocab_size=int(raw_logits.shape[-1]),
        )
    processed = process_logits_exact(
        raw_logits, temperature=temperature, top_k=top_k, top_p=1.0
    )
    return _normalize_logprobs_from_processed_logits(processed)


def _sample_token_from_target_logprobs(logprobs, source: SharedPFRSource, device) -> int:
    if isinstance(logprobs, _SparseTargetLogprobs):
        token = ms_pfr_tokens_from_sparse_logprobs(
            logprobs.active_logprobs,
            logprobs.active_token_ids,
            source=source,
            num_samples=1,
            device=device,
            full_vocab_size=logprobs.full_vocab_size,
        )[0]
    else:
        token = ms_pfr_tokens_from_logprobs(
            logprobs, source=source, num_samples=1, device=device,
        )[0]
    return int(token.item())


def _materialize_target_logprobs(logprobs) -> FloatTensor:
    if isinstance(logprobs, _SparseTargetLogprobs):
        return logprobs.dense()
    return logprobs


def _should_materialize_output_logprobs() -> bool:
    return os.getenv("MPFR_MATERIALIZE_OUTPUT_LOGPROBS", "1") != "0"


def _array_child_row_for_token(
    draft_tree: ArrayDraftTree,
    depth: int,
    row: int,
    token: int,
) -> int:
    """Return the child row for ``token`` or -1 when the draft tree misses it.

    The optimized array-tree path stores per-depth child transitions as padded
    CPU tensors.  Width is dynamic: each depth uses that depth's maximum number
    of unique children, which is bounded by the current multiplicity budget but
    is not hard-coded to any experiment B.
    """
    depth = int(depth)
    row = int(row)
    token = int(token)
    if depth < len(draft_tree.child_tokens_by_depth):
        tokens = draft_tree.child_tokens_by_depth[depth]
        rows = draft_tree.child_rows_by_depth[depth]
        counts = draft_tree.child_counts_by_depth[depth]
        if row < int(tokens.shape[0]):
            count = int(counts[row].item())
            if count <= 0:
                return -1
            row_tokens = tokens[row, :count]
            idx = torch.searchsorted(
                row_tokens,
                torch.tensor(token, dtype=row_tokens.dtype),
            )
            idx_i = int(idx.item())
            if idx_i < count and int(row_tokens[idx_i].item()) == token:
                return int(rows[row, idx_i].item())
            return -1

    if depth < len(draft_tree.child_row_by_depth):
        return int(draft_tree.child_row_by_depth[depth][row].get(token, -1))
    if depth < len(draft_tree.draft_sets_by_depth):
        draft_set = draft_tree.draft_sets_by_depth[depth][row]
        if token in draft_set:
            return -2
    return -1


@torch.no_grad()
def _target_logprobs_from_leaves_one_forward_cached(
    *,
    model,
    leaves: List[ContextKey],
    root_len: int,
    lookahead: int,
    target_past_key_values: Any,
    process_logits_kwargs: Optional[Dict[str, Any]],
    max_vocab_size: Optional[int],
) -> Tuple[Dict[ContextKey, FloatTensor], Any]:
    if not leaves:
        raise ValueError("cannot batch target over an empty leaf set")
    device = _model_device(model)
    batch_ids = _batch_from_contexts(leaves, device)  # (B, root_len + L)
    n_leaves = batch_ids.shape[0]

    if target_past_key_values is None:
        cached_n = 0
        target_past_repeated = None
    else:
        cached_n = cache_len(target_past_key_values)
        if cached_n > root_len - 1:
            raise RuntimeError(
                f"target cache too long (cached_n={cached_n}, root_len={root_len}); "
                "cache should cover at most [0, root_len - 1)"
            )
        target_past_repeated = _repeat_cache(target_past_key_values, n_leaves)

    new_input_ids = batch_ids[:, cached_n:]

    out = model(
        input_ids=new_input_ids,
        past_key_values=target_past_repeated,
        use_cache=True,
        return_dict=True,
        output_attentions=False,
        output_hidden_states=False,
    )
    new_target_cache = out.past_key_values
    logits_all = out.logits  # (B, full_seq_len - cached_n, V)
    if max_vocab_size is not None and max_vocab_size < logits_all.shape[-1]:
        logits_all = logits_all[..., :max_vocab_size]

    target_temp = _temperature_for_target(process_logits_kwargs)
    top_k = _top_k(process_logits_kwargs)
    top_p = _top_p(process_logits_kwargs)

    if os.getenv("MPFR_LAZY_TARGET_LOGPROBS", "1") != "0":
        return _LazyTargetLogprobsByContext(
            leaves=leaves,
            root_len=root_len,
            lookahead=lookahead,
            cached_n=cached_n,
            logits_all=logits_all,
            target_temp=target_temp,
            top_k=top_k,
            top_p=top_p,
        ), new_target_cache

    logprobs_by_context: Dict[ContextKey, FloatTensor] = {}
    for row, leaf in enumerate(leaves):
        for d in range(0, lookahead + 1):
            context = leaf[: root_len + d]
            if context in logprobs_by_context:
                continue
            pos = root_len + d - 1 - cached_n
            if pos < 0:
                raise RuntimeError(
                    f"output position {pos} is negative; cached_n={cached_n}, "
                    f"root_len={root_len}, d={d}"
                )
            raw_logits = logits_all[row, pos, :]
            logprobs_by_context[context] = _target_logprobs_from_raw_logits(
                raw_logits,
                temperature=target_temp,
                top_k=top_k,
                top_p=top_p,
            )

    return logprobs_by_context, new_target_cache


@torch.no_grad()
def _target_logprobs_from_array_tree_one_forward_cached(
    *,
    model,
    root: ContextKey,
    draft_tree: ArrayDraftTree,
    root_len: int,
    lookahead: int,
    target_past_key_values: Any,
    process_logits_kwargs: Optional[Dict[str, Any]],
    max_vocab_size: Optional[int],
):
    if draft_tree.leaf_token_ids.numel() == 0:
        raise ValueError("cannot batch target over an empty leaf set")
    device = _model_device(model)
    leaf_suffix_ids = draft_tree.leaf_token_ids.to(device=device, dtype=torch.long)
    root_ids = torch.tensor(root, device=device, dtype=torch.long).view(1, -1)
    batch_ids = torch.cat(
        [root_ids.expand(leaf_suffix_ids.shape[0], -1), leaf_suffix_ids],
        dim=1,
    )
    n_leaves = int(batch_ids.shape[0])

    if target_past_key_values is None:
        cached_n = 0
        target_past_repeated = None
    else:
        cached_n = cache_len(target_past_key_values)
        if cached_n > root_len - 1:
            raise RuntimeError(
                f"target cache too long (cached_n={cached_n}, root_len={root_len}); "
                "cache should cover at most [0, root_len - 1)"
            )
        target_past_repeated = _repeat_cache(target_past_key_values, n_leaves)

    out = model(
        input_ids=batch_ids[:, cached_n:],
        past_key_values=target_past_repeated,
        use_cache=True,
        return_dict=True,
        output_attentions=False,
        output_hidden_states=False,
    )
    new_target_cache = out.past_key_values
    logits_all = out.logits
    if max_vocab_size is not None and max_vocab_size < logits_all.shape[-1]:
        logits_all = logits_all[..., :max_vocab_size]

    target_temp = _temperature_for_target(process_logits_kwargs)
    top_k = _top_k(process_logits_kwargs)
    top_p = _top_p(process_logits_kwargs)
    return _LazyTargetLogprobsByArray(
        root_len=root_len,
        cached_n=cached_n,
        logits_all=logits_all,
        first_leaf_by_depth=draft_tree.first_leaf_by_depth,
        target_temp=target_temp,
        top_k=top_k,
        top_p=top_p,
    ), new_target_cache


@torch.no_grad()
def mpfr_array_torchgen_cached_block(
    *,
    model,
    ref_model,
    input_ids: LongTensor,
    lookahead: int,
    num_drafts: int,
    source_factory: PFRSourceFactory,
    max_new_tokens: int,
    target_past_key_values: Any = None,
    ref_past_key_values: Any = None,
    process_logits_kwargs: Optional[Dict[str, Any]] = None,
) -> MPFRCachedBlock:
    device = _model_device(model)
    input_ids = input_ids.to(device)
    root = _context_key(input_ids)
    root_len = len(root)
    block_len = min(int(lookahead), int(max_new_tokens))
    max_vocab_size = getattr(model.config, "vocab_size", None)

    draft_tree = build_draft_tree_array_torchgen(
        ref_model=ref_model,
        root=root,
        lookahead=block_len,
        num_drafts=num_drafts,
        source_factory=source_factory,
        process_logits_kwargs=process_logits_kwargs,
        max_vocab_size=max_vocab_size,
        past_key_values=ref_past_key_values,
    )
    if draft_tree.leaf_token_ids.numel() == 0:
        raise RuntimeError("array draft tree did not reach lookahead depth")

    logprobs_by_context, new_target_cache_repeated = (
        _target_logprobs_from_array_tree_one_forward_cached(
            model=model,
            root=root,
            draft_tree=draft_tree,
            root_len=root_len,
            lookahead=block_len,
            target_past_key_values=target_past_key_values,
            process_logits_kwargs=process_logits_kwargs,
            max_vocab_size=max_vocab_size,
        )
    )

    current = root
    current_depth = 0
    current_row = 0
    current_label = draft_tree.labels_by_level[0][0]
    output_tokens: List[int] = []
    output_logprobs: List[FloatTensor] = []
    materialize_output_logprobs = _should_materialize_output_logprobs()
    accepted_count = 0
    got_eos = False
    accepted_all = True

    for _ in range(block_len):
        logprobs = logprobs_by_context.get(current_depth, current_row)
        source = source_factory.build(current_label)
        token = _sample_token_from_target_logprobs(logprobs, source, device)

        output_tokens.append(token)
        if materialize_output_logprobs:
            output_logprobs.append(_materialize_target_logprobs(logprobs))

        if token == getattr(model.config, "eos_token_id", None):
            got_eos = True
            accepted_all = False
            break

        child_row = _array_child_row_for_token(
            draft_tree, current_depth, current_row, token
        )
        if child_row < 0:
            accepted_all = False
            break

        accepted_count += 1
        current_depth += 1
        current_row = child_row
        current = current + (token,)
        current_label = draft_tree.labels_by_level[current_depth][current_row]
        if len(output_tokens) >= max_new_tokens:
            accepted_all = False
            break

    if accepted_all and not got_eos and len(output_tokens) < max_new_tokens:
        logprobs = logprobs_by_context.get(current_depth, current_row)
        source = source_factory.build(current_label)
        token = _sample_token_from_target_logprobs(logprobs, source, device)
        output_tokens.append(token)
        if materialize_output_logprobs:
            output_logprobs.append(_materialize_target_logprobs(logprobs))
        if token == getattr(model.config, "eos_token_id", None):
            got_eos = True

    output_ids = torch.tensor([output_tokens], device=device, dtype=torch.long)
    output_logprobs_tensor = (
        torch.stack(output_logprobs, dim=0).unsqueeze(0)
        if materialize_output_logprobs
        else torch.empty(
            (1, len(output_tokens), 0),
            device=device,
            dtype=torch.float32,
        )
    )

    if current_depth == block_len:
        alive_row_idx = current_row
    else:
        alive_row_idx = draft_tree.first_leaf_by_depth[current_depth][current_row]
        if alive_row_idx < 0:
            alive_row_idx = 0

    new_cache_len = root_len + accepted_count
    truncated_target_cache = _select_and_truncate_cache(
        new_target_cache_repeated, alive_row_idx, new_cache_len
    )

    draft_cache_depth = current_depth
    draft_cache_row = current_row
    if draft_cache_depth >= len(draft_tree.cache_by_depth):
        draft_cache_depth = max(len(draft_tree.cache_by_depth) - 1, 0)
        if current_depth > 0:
            draft_cache_row = draft_tree.parent_rows_by_level[current_depth][current_row]
    draft_past_for_next = None
    if draft_tree.cache_by_depth:
        draft_cache = draft_tree.cache_by_depth[draft_cache_depth]
        if draft_cache is not None:
            draft_past_for_next = _select_cache_row(draft_cache, int(draft_cache_row))

    return MPFRCachedBlock(
        output_ids=output_ids,
        output_logprobs=output_logprobs_tensor,
        accepted_count=accepted_count,
        attempted_draft_tokens=block_len,
        draft_tree_size=draft_tree.draft_tree_size,
        target_context_count=len(logprobs_by_context),
        target_forward_calls=1,
        draft_forward_calls=draft_tree.draft_forward_calls,
        got_eos=got_eos,
        target_past_key_values=truncated_target_cache,
        draft_past_key_values=draft_past_for_next,
    )


@torch.no_grad()
def mpfr_batched_torchgen_cached_block(
    *,
    model,
    ref_model,
    input_ids: LongTensor,
    lookahead: int,
    num_drafts: int,
    source_factory: PFRSourceFactory,
    max_new_tokens: int,
    target_past_key_values: Any = None,
    ref_past_key_values: Any = None,
    process_logits_kwargs: Optional[Dict[str, Any]] = None,
) -> MPFRCachedBlock:
    if os.getenv("MPFR_ARRAY_DRAFT_TREE", "0") != "0":
        return mpfr_array_torchgen_cached_block(
            model=model,
            ref_model=ref_model,
            input_ids=input_ids,
            lookahead=lookahead,
            num_drafts=num_drafts,
            source_factory=source_factory,
            max_new_tokens=max_new_tokens,
            target_past_key_values=target_past_key_values,
            ref_past_key_values=ref_past_key_values,
            process_logits_kwargs=process_logits_kwargs,
        )

    device = _model_device(model)
    input_ids = input_ids.to(device)
    root = _context_key(input_ids)
    root_len = len(root)
    block_len = min(int(lookahead), int(max_new_tokens))
    max_vocab_size = getattr(model.config, "vocab_size", None)

    draft_tree, draft_past_by_context = build_draft_tree_torchgen(
        ref_model=ref_model,
        root=root,
        lookahead=block_len,
        num_drafts=num_drafts,
        source_factory=source_factory,
        process_logits_kwargs=process_logits_kwargs,
        max_vocab_size=max_vocab_size,
        past_key_values=ref_past_key_values,
    )

    leaves = draft_tree.levels[block_len]
    if not leaves:
        raise RuntimeError("draft tree did not reach lookahead depth")

    logprobs_by_context, new_target_cache_repeated = (
        _target_logprobs_from_leaves_one_forward_cached(
            model=model,
            leaves=leaves,
            root_len=root_len,
            lookahead=block_len,
            target_past_key_values=target_past_key_values,
            process_logits_kwargs=process_logits_kwargs,
            max_vocab_size=max_vocab_size,
        )
    )

    current = root
    output_tokens: List[int] = []
    output_logprobs: List[FloatTensor] = []
    materialize_output_logprobs = _should_materialize_output_logprobs()
    accepted_count = 0
    got_eos = False
    accepted_all = True

    for _ in range(block_len):
        logprobs = logprobs_by_context[current]
        source = _gpu_source_for_context(source_factory, current)
        token = _sample_token_from_target_logprobs(logprobs, source, device)

        output_tokens.append(token)
        if materialize_output_logprobs:
            output_logprobs.append(_materialize_target_logprobs(logprobs))

        if token == getattr(model.config, "eos_token_id", None):
            got_eos = True
            accepted_all = False
            break
        if token not in draft_tree.draft_sets.get(current, set()):
            accepted_all = False
            break

        accepted_count += 1
        current = current + (token,)
        if len(output_tokens) >= max_new_tokens:
            accepted_all = False
            break

    if accepted_all and not got_eos and len(output_tokens) < max_new_tokens:
        logprobs = logprobs_by_context[current]
        source = _gpu_source_for_context(source_factory, current)
        token = _sample_token_from_target_logprobs(logprobs, source, device)
        output_tokens.append(token)
        if materialize_output_logprobs:
            output_logprobs.append(_materialize_target_logprobs(logprobs))
        if token == getattr(model.config, "eos_token_id", None):
            got_eos = True

    output_ids = torch.tensor([output_tokens], device=device, dtype=torch.long)
    output_logprobs_tensor = (
        torch.stack(output_logprobs, dim=0).unsqueeze(0)
        if materialize_output_logprobs
        else torch.empty(
            (1, len(output_tokens), 0),
            device=device,
            dtype=torch.float32,
        )
    )

    alive_row_idx = 0
    cur_len = len(current)
    for row_idx, leaf in enumerate(leaves):
        if leaf[:cur_len] == current:
            alive_row_idx = row_idx
            break

    new_cache_len = root_len + accepted_count
    truncated_target_cache = _select_and_truncate_cache(
        new_target_cache_repeated, alive_row_idx, new_cache_len
    )

    # Same logic as ms_pfr_batched_cached: pick deepest cached draft ancestor
    # of the realized prefix, falling back to its parent if accepted_count
    # reached block_len (deepest level has no past_by_context entry).
    draft_past_for_next = draft_past_by_context.get(current)
    if draft_past_for_next is None and len(current) > root_len:
        draft_past_for_next = draft_past_by_context.get(current[:-1])

    return MPFRCachedBlock(
        output_ids=output_ids,
        output_logprobs=output_logprobs_tensor,
        accepted_count=accepted_count,
        attempted_draft_tokens=block_len,
        draft_tree_size=draft_tree.draft_tree_size,
        target_context_count=len(logprobs_by_context),
        target_forward_calls=1,
        draft_forward_calls=draft_tree.draft_forward_calls,
        got_eos=got_eos,
        target_past_key_values=truncated_target_cache,
        draft_past_key_values=draft_past_for_next,
    )


@torch.no_grad()
def finite_multi_draft_pfr_cached_generator(
    model,
    ref_model,
    input_ids: LongTensor,
    lookahead: int,
    num_drafts: int,
    max_length: int,
    private_key: bytes | str = b"1234",
    labeler: Any = None,
    process_logits_kwargs: Optional[Dict[str, Any]] = None,
    return_meta: bool = False,
    max_proposals: int = 100_000,
    allow_incomplete: bool = False,
    proposal: str = "batched_target_torchgen_cached",
) -> Iterable[Tuple[LongTensor, FloatTensor, Dict[str, Any]]]:
    del labeler, max_proposals, allow_incomplete, proposal

    if process_logits_kwargs is None:
        process_logits_kwargs = {}

    model.eval()
    ref_model.eval()
    source_factory = PFRSourceFactory(
        private_key=(private_key.encode("utf-8") if isinstance(private_key, str) else bytes(private_key))
    )
    device = _model_device(model)
    input_ids = input_ids.to(device)
    target_past_key_values = None
    ref_past_key_values = None
    generated = 0

    while generated < max_length:
        remaining = int(max_length - generated)
        if remaining <= 0:
            break
        block = mpfr_batched_torchgen_cached_block(
            model=model,
            ref_model=ref_model,
            input_ids=input_ids,
            lookahead=lookahead,
            num_drafts=num_drafts,
            source_factory=source_factory,
            max_new_tokens=remaining,
            target_past_key_values=target_past_key_values,
            ref_past_key_values=ref_past_key_values,
            process_logits_kwargs=process_logits_kwargs,
        )
        meta = {
            "accepted_count": block.accepted_count,
            "attempted_draft_tokens": block.attempted_draft_tokens,
            "draft_tree_size": block.draft_tree_size,
            "target_context_count": block.target_context_count,
            "target_forward_calls": block.target_forward_calls,
            "draft_forward_calls": block.draft_forward_calls,
            "draft_len": min(int(lookahead), remaining),
            "num_drafts": int(num_drafts),
            "proposal": "batched_target_torchgen_cached",
        }
        if return_meta:
            yield block.output_ids, block.output_logprobs, meta
        else:
            yield block.output_ids, block.output_logprobs

        input_ids = torch.cat([input_ids, block.output_ids.to(device)], dim=1)
        target_past_key_values = block.target_past_key_values
        ref_past_key_values = block.draft_past_key_values
        generated += int(block.output_ids.shape[-1])
        if block.got_eos:
            break


def finite_multi_draft_pfr_cached_sample_generator(
    model,
    ref_model,
    input_ids: LongTensor,
    n: int,
    max_length: int,
    private_key: bytes | str = b"1234",
    num_drafts: int = 2,
    B: Optional[int] = None,
    labeler: Any = None,
    process_logits_kwargs: Optional[Dict[str, Any]] = None,
    return_meta: bool = False,
    max_proposals: int = 100_000,
    allow_incomplete: bool = False,
    proposal: str = "batched_target_torchgen_cached",
):
    if B is not None:
        num_drafts = int(B)
    yield from finite_multi_draft_pfr_cached_generator(
        model=model,
        ref_model=ref_model,
        input_ids=input_ids,
        lookahead=n,
        num_drafts=num_drafts,
        max_length=max_length,
        private_key=private_key,
        labeler=labeler,
        process_logits_kwargs=process_logits_kwargs,
        return_meta=return_meta,
        max_proposals=max_proposals,
        allow_incomplete=allow_incomplete,
        proposal=proposal,
    )
