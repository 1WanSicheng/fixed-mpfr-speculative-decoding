#!/usr/bin/env python3
"""Block-level engineering profiler for MPFR and invariant multi-draft.

This script is intentionally separate from the paper experiment runners.  It
keeps the generation algorithms unchanged, but records per-block wall-clock
timings and structural counters so we can diagnose whether MPFR throughput is
limited by algorithmic work or by implementation overhead such as CPU/GPU
synchronization, Python tree management, or KV-cache manipulation.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "MPFR_spec") not in sys.path:
    sys.path.insert(0, str(ROOT / "MPFR_spec"))

from experiments import _shared as S  # noqa: E402
from accuwm.invariant_multi import (  # noqa: E402
    InvariantGenerator,
    InvariantMultiDraftStrategy,
    LogitsProcessor,
)
from accuwm.pfr import FreshNoiseSource, PFRSourceFactory  # noqa: E402
from accuwm.utils import cache_len  # noqa: E402
import MPFR_spec.mpfr_batched_torchgen_cached as MPFR  # noqa: E402


def sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def timed(callable_obj, *, sync_cuda: bool = True):
    if sync_cuda:
        sync()
    t0 = time.perf_counter()
    out = callable_obj()
    if sync_cuda:
        sync()
    return out, time.perf_counter() - t0


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def private_key_for_prompt(base_key: bytes, prompt_idx: int) -> bytes:
    return int(prompt_idx + 7).to_bytes(8, "big") + base_key


class CachedFreshNoiseSourceFactory:
    """No-watermark source factory preserving draft/verify source sharing."""

    def __init__(self):
        self._cache: Dict[bytes, FreshNoiseSource] = {}

    def build(self, label: bytes) -> FreshNoiseSource:
        source = self._cache.get(label)
        if source is None:
            source = FreshNoiseSource()
            self._cache[label] = source
        return source


@dataclass
class BlockRow:
    decoder: str
    prompt_idx: int
    block_idx: int
    lookahead: int
    num_drafts: int
    prompt_len: int
    input_len_before: int
    emitted_tokens: int
    generated_after: int
    accepted_draft_tokens: int
    attempted_draft_tokens: int
    got_eos: int
    draft_tree_size: int = 0
    num_leaves: int = 0
    target_context_count: int = 0
    draft_forward_calls: int = 0
    target_forward_calls: int = 0
    target_cache_len_before: int = 0
    draft_cache_len_before: int = 0
    target_cache_len_after: int = 0
    draft_cache_len_after: int = 0
    pre_block_sec: float = 0.0
    draft_tree_sec: float = 0.0
    target_forward_sec: float = 0.0
    target_sample_sec: float = 0.0
    cache_update_sec: float = 0.0
    block_total_sec: float = 0.0
    tokens_per_sec_block: float = 0.0


@dataclass
class PromptRow:
    decoder: str
    prompt_idx: int
    lookahead: int
    num_drafts: int
    prompt_len: int
    generated_tokens: int
    blocks: int
    total_sec: float
    token_rate: float
    tokens_per_block: float
    accepted_draft_tokens_per_block: float
    acceptance_fraction: float
    aatps: float
    avg_block_sec: float
    draft_tree_sec: float
    target_forward_sec: float
    target_sample_sec: float
    cache_update_sec: float
    draft_tree_size: int
    target_context_count: int
    draft_forward_calls: int
    target_forward_calls: int


@torch.no_grad()
def profiled_mpfr_prompt(
    *,
    target,
    draft,
    input_ids: torch.LongTensor,
    prompt_idx: int,
    lookahead: int,
    num_drafts: int,
    max_new_tokens: int,
    private_key: bytes,
    watermark: bool,
    process_logits_kwargs: Dict[str, Any],
) -> tuple[List[BlockRow], PromptRow]:
    device = MPFR._model_device(target)
    input_ids = input_ids.to(device)
    prompt_len = int(input_ids.shape[-1])
    target_past_key_values = None
    ref_past_key_values = None
    generated = 0
    block_rows: List[BlockRow] = []
    source_factory = (
        PFRSourceFactory(private_key=private_key)
        if watermark
        else CachedFreshNoiseSourceFactory()
    )
    target.eval()
    draft.eval()

    sync()
    prompt_t0 = time.perf_counter()
    while generated < max_new_tokens:
        block_t0 = time.perf_counter()
        remaining = int(max_new_tokens - generated)
        if remaining <= 0:
            break
        block_len = min(int(lookahead), remaining)
        root = MPFR._context_key(input_ids)
        root_len = len(root)
        max_vocab_size = getattr(target.config, "vocab_size", None)
        target_cache_before = cache_len(target_past_key_values)
        draft_cache_before = cache_len(ref_past_key_values)

        def build_tree():
            if os.getenv("MPFR_ARRAY_DRAFT_TREE", "0") != "0":
                return MPFR.build_draft_tree_array_torchgen(
                    ref_model=draft,
                    root=root,
                    lookahead=block_len,
                    num_drafts=num_drafts,
                    source_factory=source_factory,
                    process_logits_kwargs=process_logits_kwargs,
                    max_vocab_size=max_vocab_size,
                    past_key_values=ref_past_key_values,
                )
            return MPFR.build_draft_tree_torchgen(
                ref_model=draft,
                root=root,
                lookahead=block_len,
                num_drafts=num_drafts,
                source_factory=source_factory,
                process_logits_kwargs=process_logits_kwargs,
                max_vocab_size=max_vocab_size,
                past_key_values=ref_past_key_values,
            )

        array_tree = os.getenv("MPFR_ARRAY_DRAFT_TREE", "0") != "0"
        draft_build_out, draft_tree_sec = timed(build_tree)
        if array_tree:
            draft_tree = draft_build_out
            draft_past_by_context = None
            leaves = draft_tree.leaves
            has_leaves = draft_tree.leaf_token_ids.numel() != 0
        else:
            draft_tree, draft_past_by_context = draft_build_out
            leaves = draft_tree.levels[block_len]
            has_leaves = bool(leaves)
        if not has_leaves:
            raise RuntimeError("draft tree did not reach lookahead depth")
        num_leaf_rows = (
            int(draft_tree.leaf_token_ids.shape[0])
            if array_tree
            else len(leaves)
        )

        def target_forward():
            if array_tree:
                return MPFR._target_logprobs_from_array_tree_one_forward_cached(
                    model=target,
                    root=root,
                    draft_tree=draft_tree,
                    root_len=root_len,
                    lookahead=block_len,
                    target_past_key_values=target_past_key_values,
                    process_logits_kwargs=process_logits_kwargs,
                    max_vocab_size=max_vocab_size,
                )
            return MPFR._target_logprobs_from_leaves_one_forward_cached(
                model=target,
                leaves=leaves,
                root_len=root_len,
                lookahead=block_len,
                target_past_key_values=target_past_key_values,
                process_logits_kwargs=process_logits_kwargs,
                max_vocab_size=max_vocab_size,
            )

        (logprobs_by_context, new_target_cache_repeated), target_forward_sec = timed(
            target_forward
        )

        def sample_target_path():
            current = root
            current_depth = 0
            current_row = 0
            current_label = (
                draft_tree.labels_by_level[0][0] if array_tree else None
            )
            output_tokens: List[int] = []
            output_logprobs: List[torch.FloatTensor] = []
            materialize_output_logprobs = MPFR._should_materialize_output_logprobs()
            accepted_count = 0
            got_eos = False
            accepted_all = True
            for _ in range(block_len):
                logprobs = (
                    logprobs_by_context.get(current_depth, current_row)
                    if array_tree
                    else logprobs_by_context[current]
                )
                source = (
                    source_factory.build(current_label)
                    if array_tree
                    else MPFR._gpu_source_for_context(source_factory, current)
                )
                token = MPFR._sample_token_from_target_logprobs(
                    logprobs, source, device
                )
                output_tokens.append(token)
                if materialize_output_logprobs:
                    output_logprobs.append(MPFR._materialize_target_logprobs(logprobs))
                if token == getattr(target.config, "eos_token_id", None):
                    got_eos = True
                    accepted_all = False
                    break
                if array_tree:
                    child_row = MPFR._array_child_row_for_token(
                        draft_tree, current_depth, current_row, token
                    )
                    if child_row < 0:
                        accepted_all = False
                        break
                elif token not in draft_tree.draft_sets.get(current, set()):
                    accepted_all = False
                    break
                accepted_count += 1
                if array_tree:
                    current_depth += 1
                    current_row = child_row
                    current_label = draft_tree.labels_by_level[current_depth][
                        current_row
                    ]
                current = current + (token,)
                if len(output_tokens) >= remaining:
                    accepted_all = False
                    break
            if accepted_all and not got_eos and len(output_tokens) < remaining:
                logprobs = (
                    logprobs_by_context.get(current_depth, current_row)
                    if array_tree
                    else logprobs_by_context[current]
                )
                source = (
                    source_factory.build(current_label)
                    if array_tree
                    else MPFR._gpu_source_for_context(source_factory, current)
                )
                token = MPFR._sample_token_from_target_logprobs(
                    logprobs, source, device
                )
                output_tokens.append(token)
                if materialize_output_logprobs:
                    output_logprobs.append(MPFR._materialize_target_logprobs(logprobs))
                if token == getattr(target.config, "eos_token_id", None):
                    got_eos = True
            return (
                current,
                output_tokens,
                output_logprobs,
                accepted_count,
                got_eos,
                current_depth,
                current_row,
            )

        (
            current,
            output_tokens,
            output_logprobs,
            accepted_count,
            got_eos,
            current_depth,
            current_row,
        ), target_sample_sec = timed(sample_target_path)

        def update_caches_and_ids():
            output_ids = torch.tensor([output_tokens], device=device, dtype=torch.long)
            if array_tree:
                if current_depth == block_len:
                    alive_row_idx = current_row
                else:
                    alive_row_idx = draft_tree.first_leaf_by_depth[current_depth][
                        current_row
                    ]
                    if alive_row_idx < 0:
                        alive_row_idx = 0
            else:
                alive_row_idx = 0
                cur_len = len(current)
                for row_idx, leaf in enumerate(leaves):
                    if leaf[:cur_len] == current:
                        alive_row_idx = row_idx
                        break
            new_cache_len = root_len + accepted_count
            truncated_target_cache = MPFR._select_and_truncate_cache(
                new_target_cache_repeated, alive_row_idx, new_cache_len
            )
            if array_tree:
                draft_cache_depth = current_depth
                draft_cache_row = current_row
                if draft_cache_depth >= len(draft_tree.cache_by_depth):
                    draft_cache_depth = max(len(draft_tree.cache_by_depth) - 1, 0)
                    if current_depth > 0:
                        draft_cache_row = draft_tree.parent_rows_by_level[
                            current_depth
                        ][current_row]
                draft_past_for_next = None
                if draft_tree.cache_by_depth:
                    draft_cache = draft_tree.cache_by_depth[draft_cache_depth]
                    if draft_cache is not None:
                        draft_past_for_next = MPFR._select_cache_row(
                            draft_cache, int(draft_cache_row)
                        )
            else:
                draft_past_for_next = draft_past_by_context.get(current)
                if draft_past_for_next is None and len(current) > root_len:
                    draft_past_for_next = draft_past_by_context.get(current[:-1])
            next_input_ids = torch.cat([input_ids, output_ids.to(device)], dim=1)
            # Materialize stack to include the same small tensor work as the
            # production block; keep it local because prompt profiling does not
            # need to return logprobs.
            if output_logprobs:
                _ = torch.stack(output_logprobs, dim=0).unsqueeze(0)
            return output_ids, next_input_ids, truncated_target_cache, draft_past_for_next

        (
            output_ids,
            next_input_ids,
            next_target_past,
            next_ref_past,
        ), cache_update_sec = timed(update_caches_and_ids)

        emitted = int(output_ids.shape[-1])
        generated += emitted
        input_len_before = int(input_ids.shape[-1])
        input_ids = next_input_ids
        target_past_key_values = next_target_past
        ref_past_key_values = next_ref_past
        sync()
        block_total_sec = time.perf_counter() - block_t0
        block_rows.append(
            BlockRow(
                decoder="mpfr",
                prompt_idx=prompt_idx,
                block_idx=len(block_rows),
                lookahead=lookahead,
                num_drafts=num_drafts,
                prompt_len=prompt_len,
                input_len_before=input_len_before,
                emitted_tokens=emitted,
                generated_after=generated,
                accepted_draft_tokens=int(accepted_count),
                attempted_draft_tokens=int(block_len),
                got_eos=int(bool(got_eos)),
                draft_tree_size=int(draft_tree.draft_tree_size),
                num_leaves=num_leaf_rows,
                target_context_count=len(logprobs_by_context),
                draft_forward_calls=int(draft_tree.draft_forward_calls),
                target_forward_calls=1,
                target_cache_len_before=int(target_cache_before),
                draft_cache_len_before=int(draft_cache_before),
                target_cache_len_after=int(cache_len(target_past_key_values)),
                draft_cache_len_after=int(cache_len(ref_past_key_values)),
                draft_tree_sec=float(draft_tree_sec),
                target_forward_sec=float(target_forward_sec),
                target_sample_sec=float(target_sample_sec),
                cache_update_sec=float(cache_update_sec),
                block_total_sec=float(block_total_sec),
                tokens_per_sec_block=emitted / block_total_sec
                if block_total_sec > 0
                else float("nan"),
            )
        )
        if got_eos:
            break

    sync()
    total_sec = time.perf_counter() - prompt_t0
    blocks = max(len(block_rows), 1)
    total_accepted = sum(r.accepted_draft_tokens for r in block_rows)
    total_attempted = sum(r.attempted_draft_tokens for r in block_rows)
    tokens_per_block = generated / blocks
    accepted_per_block = total_accepted / blocks
    prompt_row = PromptRow(
        decoder="mpfr",
        prompt_idx=prompt_idx,
        lookahead=lookahead,
        num_drafts=num_drafts,
        prompt_len=prompt_len,
        generated_tokens=generated,
        blocks=len(block_rows),
        total_sec=float(total_sec),
        token_rate=generated / total_sec if total_sec > 0 else float("nan"),
        tokens_per_block=tokens_per_block,
        accepted_draft_tokens_per_block=accepted_per_block,
        acceptance_fraction=total_accepted / total_attempted
        if total_attempted > 0
        else float("nan"),
        # Keep the paper runner's historical AATPS convention available:
        # experiments/run_multi_draft.py reports generated tokens per block.
        aatps=tokens_per_block,
        avg_block_sec=total_sec / blocks,
        draft_tree_sec=sum(r.draft_tree_sec for r in block_rows),
        target_forward_sec=sum(r.target_forward_sec for r in block_rows),
        target_sample_sec=sum(r.target_sample_sec for r in block_rows),
        cache_update_sec=sum(r.cache_update_sec for r in block_rows),
        draft_tree_size=sum(r.draft_tree_size for r in block_rows),
        target_context_count=sum(r.target_context_count for r in block_rows),
        draft_forward_calls=sum(r.draft_forward_calls for r in block_rows),
        target_forward_calls=sum(r.target_forward_calls for r in block_rows),
    )
    return block_rows, prompt_row


@torch.no_grad()
def profiled_invariant_prompt(
    *,
    target,
    draft,
    tokenizer,
    input_ids: torch.LongTensor,
    prompt_idx: int,
    lookahead: int,
    num_drafts: int,
    max_new_tokens: int,
    process_logits_kwargs: Dict[str, Any],
) -> tuple[List[BlockRow], PromptRow]:
    eff_vocab = min(int(target.config.vocab_size), int(draft.config.vocab_size))

    class _StubTok:
        vocab_size = eff_vocab

    strategy = InvariantMultiDraftStrategy(
        target=target,
        drafter=draft,
        tokenizer=_StubTok(),
        max_draft_len=lookahead,
        max_num_drafts=num_drafts,
    )
    generator = InvariantGenerator(strategy)
    device = strategy.target.device
    input_ids = input_ids.to(device)
    prompt_len = int(input_ids.shape[-1])
    target_past_key_values = None
    draft_past_key_values = None
    target_temp = float(process_logits_kwargs.get("temperature", 1.0))
    draft_temp = float(process_logits_kwargs.get("draft_temperature", target_temp))
    top_p = float(process_logits_kwargs.get("top_p", 1.0))
    top_k = int(process_logits_kwargs.get("top_k", 50))
    target_logits_processor = LogitsProcessor(
        torch.tensor(target_temp, device=device).reshape((1, 1, 1)), top_p, top_k
    )
    draft_logits_processor = LogitsProcessor(
        torch.tensor(draft_temp, device=device).reshape((1, 1, 1)), top_p, top_k
    )

    def make_randomness():
        r = torch.empty(
            (max_new_tokens + generator.max_draft_len + 1, num_drafts, eff_vocab),
            device=device,
        )
        r.uniform_()
        return r

    randomness, pre_block_sec = timed(make_randomness)
    eos_token_id = int(getattr(tokenizer, "eos_token_id", 0) or 0)
    block_rows: List[BlockRow] = []
    generated = 0
    total_accept_reported = 0
    sync()
    prompt_t0 = time.perf_counter()

    while input_ids.size(-1) < prompt_len + max_new_tokens:
        block_t0 = time.perf_counter()
        input_len_before = int(input_ids.shape[-1])
        generated_before = input_len_before - prompt_len
        position = generated_before
        target_cache_before = cache_len(target_past_key_values)
        draft_cache_before = cache_len(draft_past_key_values)

        def generate_draft():
            return strategy.generate_draft(
                input_ids=input_ids,
                past_key_values=draft_past_key_values,
                logits_processor=draft_logits_processor,
                position=position,
                randomness=randomness,
            )

        draft_outputs, draft_tree_sec = timed(generate_draft)
        draft_past_key_values = draft_outputs.draft_past_key_values

        def verify_draft():
            return strategy.verify_draft(
                input_ids=draft_outputs.sequences,
                target_past_key_values=target_past_key_values,
                draft_past_key_values=draft_past_key_values,
                draft_probs=draft_outputs.draft_probs,
                logits_processor=target_logits_processor,
                position=position,
                randomness=randomness,
            )

        verify_outputs, target_forward_sec = timed(verify_draft)
        input_ids = verify_outputs.sequences
        draft_past_key_values = verify_outputs.draft_past_key_values
        target_past_key_values = verify_outputs.target_past_key_values
        emitted = int(input_ids.shape[-1] - input_len_before)
        generated = int(input_ids.shape[-1] - prompt_len)
        accepted_reported = int(verify_outputs.accept_count)
        total_accept_reported += accepted_reported
        window = min(generated, lookahead)
        got_eos = bool(window > 0 and eos_token_id in input_ids[0, -window:])
        sync()
        block_total_sec = time.perf_counter() - block_t0
        block_rows.append(
            BlockRow(
                decoder="invariant",
                prompt_idx=prompt_idx,
                block_idx=len(block_rows),
                lookahead=lookahead,
                num_drafts=num_drafts,
                prompt_len=prompt_len,
                input_len_before=input_len_before,
                emitted_tokens=emitted,
                generated_after=generated,
                accepted_draft_tokens=max(emitted - 1, 0),
                attempted_draft_tokens=lookahead,
                got_eos=int(got_eos),
                draft_tree_size=lookahead * num_drafts,
                num_leaves=num_drafts,
                target_context_count=num_drafts,
                draft_forward_calls=lookahead,
                target_forward_calls=1,
                target_cache_len_before=int(target_cache_before),
                draft_cache_len_before=int(draft_cache_before),
                target_cache_len_after=int(cache_len(target_past_key_values)),
                draft_cache_len_after=int(cache_len(draft_past_key_values)),
                pre_block_sec=pre_block_sec if len(block_rows) == 0 else 0.0,
                draft_tree_sec=float(draft_tree_sec),
                target_forward_sec=float(target_forward_sec),
                block_total_sec=float(block_total_sec),
                tokens_per_sec_block=emitted / block_total_sec
                if block_total_sec > 0
                else float("nan"),
            )
        )
        if got_eos or generated >= max_new_tokens:
            break

    sync()
    total_sec = time.perf_counter() - prompt_t0
    blocks = max(len(block_rows), 1)
    total_accepted = sum(r.accepted_draft_tokens for r in block_rows)
    total_attempted = sum(r.attempted_draft_tokens for r in block_rows)
    tokens_per_block = generated / blocks
    accepted_per_block = total_accepted / blocks
    prompt_row = PromptRow(
        decoder="invariant",
        prompt_idx=prompt_idx,
        lookahead=lookahead,
        num_drafts=num_drafts,
        prompt_len=prompt_len,
        generated_tokens=generated,
        blocks=len(block_rows),
        total_sec=float(total_sec),
        token_rate=generated / total_sec if total_sec > 0 else float("nan"),
        tokens_per_block=tokens_per_block,
        accepted_draft_tokens_per_block=accepted_per_block,
        acceptance_fraction=total_accepted / total_attempted
        if total_attempted > 0
        else float("nan"),
        aatps=tokens_per_block,
        avg_block_sec=total_sec / blocks,
        draft_tree_sec=sum(r.draft_tree_sec for r in block_rows),
        target_forward_sec=sum(r.target_forward_sec for r in block_rows),
        target_sample_sec=0.0,
        cache_update_sec=0.0,
        draft_tree_size=sum(r.draft_tree_size for r in block_rows),
        target_context_count=sum(r.target_context_count for r in block_rows),
        draft_forward_calls=sum(r.draft_forward_calls for r in block_rows),
        target_forward_calls=sum(r.target_forward_calls for r in block_rows),
    )
    return block_rows, prompt_row


def write_csv(path: Path, rows: Iterable[dict], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def summarize(prompt_rows: List[PromptRow]) -> dict:
    out = {}
    groups: Dict[tuple, List[PromptRow]] = {}
    for row in prompt_rows:
        groups.setdefault((row.decoder, row.lookahead, row.num_drafts), []).append(row)
    for key, rows in groups.items():
        decoder, lookahead, num_drafts = key
        vals = {
            "token_rate": [r.token_rate for r in rows],
            "aatps": [r.aatps for r in rows],
            "tokens_per_block": [r.tokens_per_block for r in rows],
            "accepted_draft_tokens_per_block": [
                r.accepted_draft_tokens_per_block for r in rows
            ],
            "acceptance_fraction": [r.acceptance_fraction for r in rows],
            "avg_block_sec": [r.avg_block_sec for r in rows],
            "generated_tokens": [r.generated_tokens for r in rows],
            "blocks": [r.blocks for r in rows],
        }
        item = {"count": len(rows)}
        for name, xs in vals.items():
            arr = np.asarray(xs, dtype=float)
            item[f"{name}_mean"] = float(np.nanmean(arr))
            item[f"{name}_std"] = float(np.nanstd(arr))
            item[f"{name}_cv"] = float(np.nanstd(arr) / np.nanmean(arr)) if np.nanmean(arr) else float("nan")
            item[f"{name}_p10"] = float(np.nanpercentile(arr, 10))
            item[f"{name}_p50"] = float(np.nanpercentile(arr, 50))
            item[f"{name}_p90"] = float(np.nanpercentile(arr, 90))
        out[f"{decoder}_L{lookahead}_B{num_drafts}"] = item
    return out


def parse_int_list(value: Optional[str], default: List[int]) -> List[int]:
    if value is None:
        return default
    return [int(x.strip()) for x in value.split(",") if x.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "profile")
    ap.add_argument("--prefix", type=str, default=None)
    ap.add_argument("--decoders", type=str, default="mpfr,invariant")
    ap.add_argument("--samples", type=int, default=None)
    ap.add_argument("--dataset", type=str, default=None)
    ap.add_argument("--target-model", type=str, default=None)
    ap.add_argument("--draft-model", type=str, default=None)
    ap.add_argument("--lookaheads", type=str, default=None)
    ap.add_argument("--num-drafts", type=str, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=None)
    ap.add_argument("--private-key", type=str, default=None)
    ap.add_argument("--no-watermark", action="store_true")
    ap.add_argument("--use-chat-template", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--warmup-prompts", type=int, default=1)
    args = ap.parse_args()

    config = S.load_config(args.config) if args.config else {}
    if args.samples is not None:
        config["samples"] = args.samples
    if args.dataset is not None:
        config["dataset"] = args.dataset
    if args.target_model is not None:
        config["target_model"] = args.target_model
    if args.draft_model is not None:
        config["draft_model"] = args.draft_model
    if args.max_new_tokens is not None:
        config["max_new_tokens"] = args.max_new_tokens
    if args.private_key is not None:
        config["private_key"] = args.private_key
    if args.use_chat_template is not None:
        config["use_chat_template"] = args.use_chat_template

    lookaheads = parse_int_list(args.lookaheads, list(config.get("lookaheads", [4])))
    num_drafts = parse_int_list(args.num_drafts, list(config.get("num_drafts", [2, 4])))
    samples = int(config.get("samples", 5))
    dataset = str(config.get("dataset", "cnn_dailymail"))
    max_new_tokens = int(config.get("max_new_tokens", 128))
    use_chat_template = bool(config.get("use_chat_template", True))
    base_key = S.private_key_from_str(config.get("private_key", "1234"))
    process_logits_kwargs = S.build_process_logits_kwargs(config.get("process_logits"))
    decoders = [d.strip() for d in args.decoders.split(",") if d.strip()]

    seed_everything(args.seed)
    target, draft, tokenizer, _device = S.load_models_and_tokenizer(config)
    prompts = S.load_prompts(dataset, samples)

    if args.warmup_prompts > 0 and prompts:
        warm_prompt = prompts[0]
        warm_input = S.encode_prompt(
            tokenizer, warm_prompt, target.device, use_chat_template=use_chat_template
        )
        for _ in range(args.warmup_prompts):
            if "mpfr" in decoders:
                profiled_mpfr_prompt(
                    target=target,
                    draft=draft,
                    input_ids=warm_input,
                    prompt_idx=-1,
                    lookahead=lookaheads[0],
                    num_drafts=num_drafts[0],
                    max_new_tokens=min(max_new_tokens, 16),
                    private_key=private_key_for_prompt(base_key, -1),
                    watermark=not args.no_watermark,
                    process_logits_kwargs=process_logits_kwargs,
                )

    all_blocks: List[BlockRow] = []
    all_prompts: List[PromptRow] = []
    for decoder in decoders:
        if decoder not in {"mpfr", "invariant"}:
            raise ValueError(f"unknown decoder {decoder!r}; choose mpfr,invariant")
        for lookahead in lookaheads:
            for b in num_drafts:
                for prompt_idx, prompt in enumerate(prompts):
                    input_ids = S.encode_prompt(
                        tokenizer,
                        prompt,
                        target.device,
                        use_chat_template=use_chat_template,
                    )
                    seed_everything(args.seed + prompt_idx)
                    if decoder == "mpfr":
                        blocks, prow = profiled_mpfr_prompt(
                            target=target,
                            draft=draft,
                            input_ids=input_ids,
                            prompt_idx=prompt_idx,
                            lookahead=lookahead,
                            num_drafts=b,
                            max_new_tokens=max_new_tokens,
                            private_key=private_key_for_prompt(base_key, prompt_idx),
                            watermark=not args.no_watermark,
                            process_logits_kwargs=process_logits_kwargs,
                        )
                    else:
                        blocks, prow = profiled_invariant_prompt(
                            target=target,
                            draft=draft,
                            tokenizer=tokenizer,
                            input_ids=input_ids,
                            prompt_idx=prompt_idx,
                            lookahead=lookahead,
                            num_drafts=b,
                            max_new_tokens=max_new_tokens,
                            process_logits_kwargs=process_logits_kwargs,
                        )
                    all_blocks.extend(blocks)
                    all_prompts.append(prow)
                    print(
                        f"[{decoder} L={lookahead} B={b} p={prompt_idx}] "
                        f"tok={prow.generated_tokens} blocks={prow.blocks} "
                        f"tok/block={prow.tokens_per_block:.3f} "
                        f"acc/block={prow.accepted_draft_tokens_per_block:.3f} "
                        f"TR={prow.token_rate:.2f} "
                        f"draft={prow.draft_tree_sec:.2f}s target={prow.target_forward_sec:.2f}s "
                        f"sample={prow.target_sample_sec:.2f}s"
                    )

    prefix = args.prefix or datetime.now().strftime("profile_%Y%m%d_%H%M%S")
    out_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    block_csv = out_dir / f"{prefix}_blocks.csv"
    prompt_csv = out_dir / f"{prefix}_prompts.csv"
    summary_json = out_dir / f"{prefix}_summary.json"
    write_csv(block_csv, [asdict(r) for r in all_blocks], list(asdict(all_blocks[0]).keys()) if all_blocks else [])
    write_csv(prompt_csv, [asdict(r) for r in all_prompts], list(asdict(all_prompts[0]).keys()) if all_prompts else [])
    summary = {
        "config": config,
        "decoders": decoders,
        "lookaheads": lookaheads,
        "num_drafts": num_drafts,
        "summary": summarize(all_prompts),
        "block_csv": str(block_csv),
        "prompt_csv": str(prompt_csv),
    }
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {block_csv}")
    print(f"wrote {prompt_csv}")
    print(f"wrote {summary_json}")


if __name__ == "__main__":
    main()
