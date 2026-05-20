"""
Multi-draft utility primitives shared across PFR codepaths.

This module hosts the small, stateless building blocks that the multi-draft
speculative decoding implementations need:

  - ContextKey / MultiDraftBlock dataclasses
  - prefix-key helpers (`_context_key`, `_batch_from_keys`, `_prefix_label_from_key`)
  - per-context source + label cache (`ContextRuntimeCache`, `_new_context_cache`)
  - cache row helpers (`_repeat_cache`, `_select_cache_row`, `_advance_cache`)
  - the GPU MPFR sampling primitive (`ms_pfr_tokens_from_logprobs`)
  - the draft-tree builder (`build_multi_draft_tree`)

The actual multi-draft generators (`multi_draft_pfr_block`,
`multi_draft_pfr_sample_generator`, etc.) used to live alongside these
primitives but have been retired in favour of the cached batched-verify
variants under `MPFR_spec/`.  Keeping the primitives here lets those
variants (and the B=1 cached pipeline in `accuwm.pfr`) share a single source
of truth without dragging the obsolete sequential block-level code along.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any, Iterable

import torch
import torch.nn.functional as F
from torch import FloatTensor, LongTensor
from torch.utils._pytree import tree_map

from .pfr import (
    AbstractLabeler,
    PFRSourceFactory,
    PrefixLabeler,
    SharedPFRSource,
    _get_seed,
    _safe_log,
)
from .utils import (
    cache_is_dynamic,
    cache_is_legacy,
    cache_len,
    dynamic_cache_from_legacy,
    dynamic_cache_to_legacy,
    process_logits,
)


ContextKey = tuple[int, ...]
_STATELESS_UNIFORM_MOD = 2_147_483_647


@dataclass
class MultiDraftBlock:
    output_ids: LongTensor
    output_logprobs: FloatTensor
    accepted_count: int
    draft_tree_size: int
    target_context_count: int
    target_past_key_values: any
    draft_past_key_values: any
    got_eos: bool


def _context_key(ids: LongTensor) -> ContextKey:
    return tuple(int(x) for x in ids[0].detach().cpu().tolist())


def _batch_from_keys(keys: Iterable[ContextKey], device) -> LongTensor:
    key_list = list(keys)
    if not key_list:
        raise ValueError("cannot build an empty context batch")
    return torch.tensor(key_list, device=device, dtype=torch.long)


def _prefix_label_from_key(key: ContextKey, include_length: bool = True) -> bytes:
    payload = b"".join(int(token).to_bytes(4, "little", signed=True) for token in key)
    if not include_length:
        return payload
    return len(key).to_bytes(8, byteorder="big", signed=False) + payload


@dataclass
class ContextRuntimeCache:
    labeler: AbstractLabeler
    source_factory: PFRSourceFactory
    device: torch.device
    ids_by_key: dict[ContextKey, LongTensor]
    label_by_key: dict[ContextKey, bytes]
    source_by_key: dict[ContextKey, SharedPFRSource]

    def ids(self, key: ContextKey) -> LongTensor:
        ids = self.ids_by_key.get(key)
        if ids is None:
            ids = torch.tensor([key], device=self.device, dtype=torch.long)
            self.ids_by_key[key] = ids
        return ids

    def label(self, key: ContextKey) -> bytes:
        label = self.label_by_key.get(key)
        if label is None:
            if isinstance(self.labeler, PrefixLabeler):
                label = _prefix_label_from_key(
                    key,
                    include_length=self.labeler.include_length,
                )
            else:
                label = self.labeler.label(self.ids(key))
            self.label_by_key[key] = label
        return label

    def source(self, key: ContextKey) -> SharedPFRSource:
        source = self.source_by_key.get(key)
        if source is None:
            source = self.source_factory.build(self.label(key))
            self.source_by_key[key] = source
        return source


def _repeat_cache(past_key_values, batch_size: int):
    if past_key_values is None:
        return None
    if cache_is_legacy(past_key_values):
        return tree_map(lambda x: x.repeat((batch_size, 1, 1, 1)), past_key_values)
    if cache_is_dynamic(past_key_values):
        legacy_cache = dynamic_cache_to_legacy(past_key_values)
        repeated = tree_map(lambda x: x.repeat((batch_size, 1, 1, 1)), legacy_cache)
        return dynamic_cache_from_legacy(repeated)
    return None


def _select_cache_row(past_key_values, row: int):
    if past_key_values is None:
        return None
    if cache_is_legacy(past_key_values):
        return tree_map(lambda x: x[row : row + 1], past_key_values)
    if cache_is_dynamic(past_key_values):
        legacy_cache = dynamic_cache_to_legacy(past_key_values)
        selected = tree_map(lambda x: x[row : row + 1], legacy_cache)
        return dynamic_cache_from_legacy(selected)
    return None


def _gather_cache_rows(past_key_values, row_indices: torch.LongTensor):
    """Gather rows of a B-batched KV cache by ``row_indices``.

    Used inside the draft-tree builder to avoid re-encoding ``[cached_n:]``
    suffixes at every depth: instead of re-feeding the cross-block cache
    plus a growing suffix, we keep ``level_cache`` aligned with
    ``prev_level`` and at each depth gather rows by their parents' indices
    in the previous level.  Each subsequent forward then sees only the
    1 new token per row, mirroring InvariantMultiDraftStrategy's pattern.

    ``row_indices`` is a 1D LongTensor (length n_new_rows) on the same
    device as the cache tensors.
    """
    if past_key_values is None:
        return None
    if cache_is_legacy(past_key_values):
        return tree_map(
            lambda x: x.index_select(0, row_indices.to(x.device)), past_key_values
        )
    if cache_is_dynamic(past_key_values):
        legacy_cache = dynamic_cache_to_legacy(past_key_values)
        gathered = tree_map(
            lambda x: x.index_select(0, row_indices.to(x.device)), legacy_cache
        )
        return dynamic_cache_from_legacy(gathered)
    return None


@torch.no_grad()
def _advance_cache(model, past_key_values, token_id: int):
    token = torch.tensor([[token_id]], device=model.device, dtype=torch.long)
    output = model(
        token,
        past_key_values=past_key_values,
        use_cache=True,
        return_dict=True,
        output_attentions=False,
        output_hidden_states=False,
    )
    return output.past_key_values


def _use_stateless_keyed_uniform() -> bool:
    return os.getenv("MPFR_KEYED_UNIFORM_MODE", "torch").strip().lower() == "stateless"


def _stateless_uniform_from_sparse_sources(
    sources: list[SharedPFRSource],
    active_token_ids: LongTensor,
    num_samples: int,
    device,
) -> FloatTensor:
    """Deterministic vectorized U(0,1) keyed by source seed, sample, token.

    This is an engineering-mode RNG family for generation experiments.  It
    preserves draft/target first-clock coupling when both sides use the same
    source and token ids, while avoiding per-source torch.Generator seeding and
    full-vocabulary random tensors.  It is not bit-compatible with the default
    torch.Generator(cuda) family; detector recovery must run with the same
    ``MPFR_KEYED_UNIFORM_MODE=stateless`` setting.
    """
    if active_token_ids.dim() == 1:
        active_token_ids = active_token_ids.unsqueeze(0)
    if active_token_ids.dim() != 2:
        raise ValueError("active_token_ids must be 1D or 2D")
    if active_token_ids.shape[0] != len(sources):
        raise ValueError("source/token row count mismatch")
    if num_samples <= 0:
        return torch.empty(
            (len(sources), 0, int(active_token_ids.shape[-1])),
            device=device,
            dtype=torch.float32,
        )

    modulus = _STATELESS_UNIFORM_MOD
    seeds = torch.tensor(
        [int(src.seed()) % modulus for src in sources],
        device=device,
        dtype=torch.long,
    ).view(-1, 1, 1)
    tokens = active_token_ids.to(device=device, dtype=torch.long).remainder(
        modulus
    ).unsqueeze(1)
    samples = torch.arange(
        int(num_samples), device=device, dtype=torch.long
    ).view(1, -1, 1)

    # Two small prime-mod LCG-style mixes.  Values stay below int64 limits
    # before each remainder, so behavior is stable across CPU/GPU backends.
    x = torch.remainder(
        seeds + tokens * 1_103_515_245 + (samples + 1) * 12_345 + 1_013_904_223,
        modulus,
    )
    x = torch.remainder(x * 48_271 + seeds * 31 + tokens * 17 + 1, modulus)
    x = torch.remainder(x * 69_621 + samples * 7_919 + 11, modulus)
    return (x.to(torch.float32) + 0.5) / float(modulus)


def _stateless_uniform_from_sparse_labels(
    labels: list[bytes],
    private_key: bytes,
    active_token_ids: LongTensor,
    num_samples: int,
    device,
) -> FloatTensor:
    """Label-direct variant of ``_stateless_uniform_from_sparse_sources``.

    This avoids building one ``SharedPFRSource`` object per draft-tree row in
    the high-throughput stateless RNG mode.  The arithmetic is intentionally
    identical to ``_stateless_uniform_from_sparse_sources`` so generation and
    detector recovery can share the same keyed uniform family.
    """
    if active_token_ids.dim() == 1:
        active_token_ids = active_token_ids.unsqueeze(0)
    if active_token_ids.dim() != 2:
        raise ValueError("active_token_ids must be 1D or 2D")
    if active_token_ids.shape[0] != len(labels):
        raise ValueError("label/token row count mismatch")
    if num_samples <= 0:
        return torch.empty(
            (len(labels), 0, int(active_token_ids.shape[-1])),
            device=device,
            dtype=torch.float32,
        )

    modulus = _STATELESS_UNIFORM_MOD
    seeds = torch.tensor(
        [_get_seed(label, private_key) % modulus for label in labels],
        device=device,
        dtype=torch.long,
    ).view(-1, 1, 1)
    tokens = active_token_ids.to(device=device, dtype=torch.long).remainder(
        modulus
    ).unsqueeze(1)
    samples = torch.arange(
        int(num_samples), device=device, dtype=torch.long
    ).view(1, -1, 1)

    x = torch.remainder(
        seeds + tokens * 1_103_515_245 + (samples + 1) * 12_345 + 1_013_904_223,
        modulus,
    )
    x = torch.remainder(x * 48_271 + seeds * 31 + tokens * 17 + 1, modulus)
    x = torch.remainder(x * 69_621 + samples * 7_919 + 11, modulus)
    return (x.to(torch.float32) + 0.5) / float(modulus)


def _new_context_cache(
    labeler: AbstractLabeler,
    source_factory: PFRSourceFactory,
    device,
    label_by_key: dict[ContextKey, bytes] | None = None,
    source_by_key: dict[ContextKey, SharedPFRSource] | None = None,
) -> ContextRuntimeCache:
    return ContextRuntimeCache(
        labeler=labeler,
        source_factory=source_factory,
        device=torch.device(device),
        ids_by_key={},
        label_by_key=label_by_key if label_by_key is not None else {},
        source_by_key=source_by_key if source_by_key is not None else {},
    )


def ms_pfr_tokens_from_logprobs(
    logprobs: FloatTensor,
    source: SharedPFRSource,
    num_samples: int,
    device,
    *,
    generator=None,
) -> LongTensor:
    """Return the token ids for the first ``num_samples`` arrivals in a shared
    Poisson race.

    For each vocabulary item ``v`` with probability ``p_v``, the arrival
    process has rate ``p_v``.  The kth arrival time for that item is the
    cumulative sum of kth independent ``Exp(1)`` noises divided by ``p_v``.
    Taking the first global arrivals can therefore produce repeated token
    ids, which are later collapsed into branch multiplicities.

    ``generator`` is an optional pre-allocated ``torch.Generator`` reused by
    the multi-draft hot path; it gets re-seeded in place via the source's
    ``seed()``.  Output bytes are identical to the no-generator path because
    ``torch.rand(shape, generator=g)`` is deterministic in ``(seed, shape)``.
    """
    if num_samples <= 0:
        return torch.empty((0,), device=device, dtype=torch.long)

    if logprobs.dim() == 2:
        if logprobs.shape[0] != 1:
            raise ValueError("batched MS-PFR is handled by the caller")
        logprobs = logprobs[0]
    if _use_stateless_keyed_uniform():
        active_mask = torch.isfinite(logprobs)
        active_token_ids = torch.nonzero(active_mask, as_tuple=False).flatten()
        if active_token_ids.numel() == 0:
            raise ValueError("empty finite support in stateless MS-PFR")
        active_logprobs = logprobs.index_select(0, active_token_ids)
        return ms_pfr_tokens_from_sparse_logprobs(
            active_logprobs,
            active_token_ids,
            source=source,
            num_samples=num_samples,
            device=device,
            full_vocab_size=int(logprobs.shape[-1]),
            generator=generator,
        )
    probs = logprobs.exp()
    vocab_size = probs.shape[-1]

    uniform_noise = source.uniform_noise(
        (num_samples, vocab_size), device=device, generator=generator,
    )
    exp_interarrival = -_safe_log(uniform_noise)
    arrival_times = torch.cumsum(exp_interarrival, dim=0)
    arrival_times = torch.where(
        probs.unsqueeze(0) > 0,
        arrival_times / probs.unsqueeze(0),
        torch.full_like(arrival_times, float("inf")),
    )

    flat_winners = torch.topk(
        arrival_times.flatten(),
        k=num_samples,
        largest=False,
        sorted=True,
    ).indices
    return (flat_winners % vocab_size).to(torch.long)


def ms_pfr_tokens_from_sparse_logprobs(
    active_logprobs: FloatTensor,
    active_token_ids: LongTensor,
    source: SharedPFRSource,
    num_samples: int,
    device,
    *,
    full_vocab_size: int,
    generator=None,
) -> LongTensor:
    """MPFR race restricted to a finite active support.

    ``process_logits`` usually top-k masks almost the whole vocabulary.  The
    original dense primitive still performed cumsum/division/topk over every
    vocab column.

    By default, this helper keeps the same keyed torch RNG stream by first
    drawing the full ``(num_samples, full_vocab_size)`` noise tensor, then
    gathering the active token columns.  That preserves byte-for-byte winners
    relative to ``ms_pfr_tokens_from_logprobs`` while avoiding dense arithmetic
    over masked columns.

    Set ``MPFR_SPARSE_NOISE_MODE=hybrid`` for a more aggressive engineering
    path: draw the first arrival row from the full vocabulary (preserving the
    target/draft first-clock coupling), then draw later local-arrival rows only
    on the active support.  This changes only draft proposal construction for
    ``num_samples > 1``; target-side sampling still uses the dense primitive.
    """
    if num_samples <= 0:
        return torch.empty((0,), device=device, dtype=torch.long)
    if active_logprobs.dim() != 1:
        raise ValueError("active_logprobs must be a 1D tensor")
    if active_token_ids.dim() != 1:
        raise ValueError("active_token_ids must be a 1D tensor")
    if active_logprobs.shape[0] != active_token_ids.shape[0]:
        raise ValueError("active_logprobs/token id size mismatch")
    if active_token_ids.numel() == 0:
        raise ValueError("empty finite support in sparse MS-PFR")

    active_token_ids = active_token_ids.to(device=device, dtype=torch.long)
    probs = active_logprobs.exp()
    active_size = int(probs.shape[-1])

    if _use_stateless_keyed_uniform():
        uniform_noise = _stateless_uniform_from_sparse_sources(
            [source], active_token_ids, int(num_samples), device
        )[0]
    else:
        mode = os.getenv("MPFR_SPARSE_NOISE_MODE", "full").strip().lower()
        if mode in {"hybrid_skip_single", "skip_single"} and num_samples == 1:
            if generator is None:
                generator = torch.Generator(device=device)
            uniform_noise = torch.rand(
                (1, active_size),
                device=device,
                dtype=torch.float32,
                generator=generator,
            )
        elif mode in {"hybrid", "hybrid_skip_single", "skip_single"} and num_samples > 1:
            if generator is None:
                generator = torch.Generator(device=device)
            first_full = source.uniform_noise(
                (1, int(full_vocab_size)), device=device, generator=generator,
            )
            first_noise = first_full.index_select(1, active_token_ids)
            extra_noise = torch.rand(
                (num_samples - 1, active_size),
                device=device,
                dtype=torch.float32,
                generator=generator,
            )
            uniform_noise = torch.cat([first_noise, extra_noise], dim=0)
        else:
            full_noise = source.uniform_noise(
                (num_samples, int(full_vocab_size)), device=device, generator=generator,
            )
            uniform_noise = full_noise.index_select(1, active_token_ids)
    exp_interarrival = -_safe_log(uniform_noise)
    arrival_times = torch.cumsum(exp_interarrival, dim=0) / probs.unsqueeze(0)

    flat_winners = torch.topk(
        arrival_times.flatten(),
        k=num_samples,
        largest=False,
        sorted=True,
    ).indices
    return active_token_ids[(flat_winners % active_size).to(torch.long)]


def ms_pfr_tokens_from_batched_sparse_logprobs(
    active_logprobs: FloatTensor,
    active_token_ids: LongTensor,
    sources: list[SharedPFRSource],
    num_samples_per_row: list[int],
    device,
    *,
    full_vocab_size: int,
    generator=None,
) -> LongTensor:
    """Batched sparse MS-PFR for one draft-tree depth.

    Each row still uses its own keyed PFR source and therefore its own seeded
    RNG stream.  The generation order and tensor shapes per source mirror
    ``ms_pfr_tokens_from_sparse_logprobs`` exactly; only the cumsum/divide/topk
    arithmetic is fused across rows.  The returned tensor has shape
    ``(rows, max(num_samples_per_row))`` and callers read only each row's
    requested prefix.
    """
    if active_logprobs.dim() != 2:
        raise ValueError("active_logprobs must be a 2D tensor")
    if active_token_ids.dim() != 2:
        raise ValueError("active_token_ids must be a 2D tensor")
    if active_logprobs.shape != active_token_ids.shape:
        raise ValueError("active_logprobs/token id size mismatch")
    n_rows = int(active_logprobs.shape[0])
    if n_rows != len(sources) or n_rows != len(num_samples_per_row):
        raise ValueError("batched sparse PFR row count mismatch")
    if n_rows == 0:
        return torch.empty((0, 0), device=device, dtype=torch.long)

    samples = [int(m) for m in num_samples_per_row]
    if any(m <= 0 for m in samples):
        raise ValueError("num_samples_per_row must be positive")
    active_token_ids = active_token_ids.to(device=device, dtype=torch.long)
    probs = active_logprobs.exp()
    active_size = int(probs.shape[-1])
    max_samples = max(samples)

    if _use_stateless_keyed_uniform():
        uniform_noise = _stateless_uniform_from_sparse_sources(
            sources, active_token_ids, max_samples, device
        )
        valid_mask = (
            torch.arange(max_samples, device=device).view(1, max_samples, 1)
            < torch.tensor(samples, device=device, dtype=torch.long).view(n_rows, 1, 1)
        )
    else:
        if generator is None:
            generator = torch.Generator(device=device)

        mode = os.getenv("MPFR_SPARSE_NOISE_MODE", "full").strip().lower()
        uniform_noise = torch.empty(
            (n_rows, max_samples, active_size),
            device=device,
            dtype=torch.float32,
        )
        valid_mask = torch.zeros(
            (n_rows, max_samples, 1),
            device=device,
            dtype=torch.bool,
        )
        for row, (source, num_samples) in enumerate(zip(sources, samples)):
            valid_mask[row, :num_samples, :] = True
            row_active_ids = active_token_ids[row]
            if mode in {"hybrid_skip_single", "skip_single"} and num_samples == 1:
                uniform_noise[row, :1, :] = torch.rand(
                    (1, active_size),
                    device=device,
                    dtype=torch.float32,
                    generator=generator,
                )
            elif mode in {"hybrid", "hybrid_skip_single", "skip_single"} and num_samples > 1:
                first_full = source.uniform_noise(
                    (1, int(full_vocab_size)), device=device, generator=generator,
                )
                uniform_noise[row, :1, :] = first_full.index_select(1, row_active_ids)
                uniform_noise[row, 1:num_samples, :] = torch.rand(
                    (num_samples - 1, active_size),
                    device=device,
                    dtype=torch.float32,
                    generator=generator,
                )
            else:
                full_noise = source.uniform_noise(
                    (num_samples, int(full_vocab_size)),
                    device=device,
                    generator=generator,
                )
                uniform_noise[row, :num_samples, :] = full_noise.index_select(
                    1, row_active_ids
                )

    exp_interarrival = -_safe_log(uniform_noise)
    arrival_times = torch.cumsum(exp_interarrival, dim=1) / probs.unsqueeze(1)
    arrival_times = torch.where(
        valid_mask,
        arrival_times,
        torch.full_like(arrival_times, float("inf")),
    )

    flat_winners = torch.topk(
        arrival_times.flatten(start_dim=1),
        k=max_samples,
        largest=False,
        sorted=True,
    ).indices
    active_winners = (flat_winners % active_size).to(torch.long)
    return torch.gather(active_token_ids, 1, active_winners)


def ms_pfr_tokens_from_batched_sparse_labels(
    active_logprobs: FloatTensor,
    active_token_ids: LongTensor,
    labels: list[bytes],
    private_key: bytes,
    num_samples_per_row: list[int],
    device,
    *,
    full_vocab_size: int,
    generator=None,
) -> LongTensor:
    """Batched sparse MS-PFR using labels directly instead of source objects.

    This mirrors ``ms_pfr_tokens_from_batched_sparse_logprobs`` in the default
    torch RNG mode while avoiding construction of one ``SharedPFRSource`` per
    row in array-tree draft expansion.  The seeded ``torch.rand`` calls use the
    same ``_get_seed(label, private_key)`` family as ``SharedPFRSource``.
    """
    if active_logprobs.dim() != 2:
        raise ValueError("active_logprobs must be a 2D tensor")
    if active_token_ids.dim() != 2:
        raise ValueError("active_token_ids must be a 2D tensor")
    if active_logprobs.shape != active_token_ids.shape:
        raise ValueError("active_logprobs/token id size mismatch")
    n_rows = int(active_logprobs.shape[0])
    if n_rows != len(labels) or n_rows != len(num_samples_per_row):
        raise ValueError("batched sparse PFR label row count mismatch")
    if n_rows == 0:
        return torch.empty((0, 0), device=device, dtype=torch.long)

    samples = [int(m) for m in num_samples_per_row]
    if any(m <= 0 for m in samples):
        raise ValueError("num_samples_per_row must be positive")
    active_token_ids = active_token_ids.to(device=device, dtype=torch.long)
    probs = active_logprobs.exp()
    active_size = int(probs.shape[-1])
    max_samples = max(samples)
    valid_mask = torch.zeros(
        (n_rows, max_samples, 1),
        device=device,
        dtype=torch.bool,
    )
    for row, num_samples in enumerate(samples):
        valid_mask[row, :num_samples, :] = True
    if _use_stateless_keyed_uniform():
        uniform_noise = _stateless_uniform_from_sparse_labels(
            labels, private_key, active_token_ids, max_samples, device
        )
    else:
        if generator is None:
            generator = torch.Generator(device=device)

        mode = os.getenv("MPFR_SPARSE_NOISE_MODE", "full").strip().lower()
        uniform_noise = torch.empty(
            (n_rows, max_samples, active_size),
            device=device,
            dtype=torch.float32,
        )
        for row, (label, num_samples) in enumerate(zip(labels, samples)):
            row_active_ids = active_token_ids[row]
            if mode in {"hybrid_skip_single", "skip_single"} and num_samples == 1:
                uniform_noise[row, :1, :] = torch.rand(
                    (1, active_size),
                    device=device,
                    dtype=torch.float32,
                    generator=generator,
                )
            elif mode in {"hybrid", "hybrid_skip_single", "skip_single"} and num_samples > 1:
                generator.manual_seed(_get_seed(label, private_key))
                first_full = torch.rand(
                    (1, int(full_vocab_size)),
                    device=device,
                    dtype=torch.float32,
                    generator=generator,
                )
                uniform_noise[row, :1, :] = first_full.index_select(1, row_active_ids)
                uniform_noise[row, 1:num_samples, :] = torch.rand(
                    (num_samples - 1, active_size),
                    device=device,
                    dtype=torch.float32,
                    generator=generator,
                )
            else:
                generator.manual_seed(_get_seed(label, private_key))
                full_noise = torch.rand(
                    (num_samples, int(full_vocab_size)),
                    device=device,
                    dtype=torch.float32,
                    generator=generator,
                )
                uniform_noise[row, :num_samples, :] = full_noise.index_select(
                    1, row_active_ids
                )

    exp_interarrival = -_safe_log(uniform_noise)
    arrival_times = torch.cumsum(exp_interarrival, dim=1) / probs.unsqueeze(1)
    arrival_times = torch.where(
        valid_mask,
        arrival_times,
        torch.full_like(arrival_times, float("inf")),
    )

    flat_winners = torch.topk(
        arrival_times.flatten(start_dim=1),
        k=max_samples,
        largest=False,
        sorted=True,
    ).indices
    active_winners = (flat_winners % active_size).to(torch.long)
    return torch.gather(active_token_ids, 1, active_winners)


def _select_no_cumsum_sparse_tokens(
    uniform_noise: FloatTensor,
    active_logprobs: FloatTensor,
    active_token_ids: LongTensor,
    samples: list[int],
    *,
    strategy: str,
) -> LongTensor:
    """Select sparse draft tokens without Poisson renewal cumsum.

    ``rowwise_pfr`` treats each sample row as an independent first-arrival PFR
    race and returns one winner per row.  ``matrix_topb`` flattens all valid
    one-shot clocks for a parent row and returns the fastest ``max_samples``.
    Both are proposal-only variants; target sampling/verification remains
    unchanged in the caller.
    """
    if strategy not in {"rowwise_pfr", "matrix_topb"}:
        raise ValueError(f"unknown no-cumsum sparse strategy: {strategy}")
    if uniform_noise.dim() != 3:
        raise ValueError("uniform_noise must be (rows, samples, active_size)")
    n_rows, max_samples, active_size = uniform_noise.shape
    probs = active_logprobs.exp()
    arrival_times = -_safe_log(uniform_noise) / probs.unsqueeze(1)
    active_token_ids = active_token_ids.to(device=uniform_noise.device, dtype=torch.long)

    if strategy == "rowwise_pfr":
        winner_cols = torch.argmin(arrival_times, dim=2)
        return torch.gather(active_token_ids, 1, winner_cols)

    valid_mask = (
        torch.arange(max_samples, device=uniform_noise.device).view(1, max_samples, 1)
        < torch.tensor(samples, device=uniform_noise.device, dtype=torch.long).view(
            n_rows, 1, 1
        )
    )
    arrival_times = torch.where(
        valid_mask,
        arrival_times,
        torch.full_like(arrival_times, float("inf")),
    )
    flat_winners = torch.topk(
        arrival_times.flatten(start_dim=1),
        k=max_samples,
        largest=False,
        sorted=True,
    ).indices
    active_winners = (flat_winners % active_size).to(torch.long)
    return torch.gather(active_token_ids, 1, active_winners)


def ms_pfr_tokens_from_batched_sparse_no_cumsum(
    active_logprobs: FloatTensor,
    active_token_ids: LongTensor,
    sources: list[Any],
    num_samples_per_row: list[int],
    device,
    *,
    full_vocab_size: int,
    strategy: str,
    generator=None,
) -> LongTensor:
    """Batched sparse one-shot-clock draft sampler for source objects."""
    if active_logprobs.dim() != 2:
        raise ValueError("active_logprobs must be a 2D tensor")
    if active_token_ids.dim() != 2:
        raise ValueError("active_token_ids must be a 2D tensor")
    if active_logprobs.shape != active_token_ids.shape:
        raise ValueError("active_logprobs/token id size mismatch")
    n_rows = int(active_logprobs.shape[0])
    if n_rows != len(sources) or n_rows != len(num_samples_per_row):
        raise ValueError("batched sparse PFR row count mismatch")
    if n_rows == 0:
        return torch.empty((0, 0), device=device, dtype=torch.long)

    samples = [int(m) for m in num_samples_per_row]
    if any(m <= 0 for m in samples):
        raise ValueError("num_samples_per_row must be positive")
    active_token_ids = active_token_ids.to(device=device, dtype=torch.long)
    active_size = int(active_logprobs.shape[-1])
    max_samples = max(samples)

    if _use_stateless_keyed_uniform():
        uniform_noise = _stateless_uniform_from_sparse_sources(
            sources, active_token_ids, max_samples, device
        )
    else:
        if generator is None:
            generator = torch.Generator(device=device)
        mode = os.getenv("MPFR_SPARSE_NOISE_MODE", "full").strip().lower()
        uniform_noise = torch.ones(
            (n_rows, max_samples, active_size),
            device=device,
            dtype=torch.float32,
        )
        for row, (source, num_samples) in enumerate(zip(sources, samples)):
            row_active_ids = active_token_ids[row]
            if mode in {"hybrid", "hybrid_skip_single", "skip_single"}:
                first_full = source.uniform_noise(
                    (1, int(full_vocab_size)), device=device, generator=generator,
                )
                uniform_noise[row, :1, :] = first_full.index_select(1, row_active_ids)
                if num_samples > 1:
                    uniform_noise[row, 1:num_samples, :] = torch.rand(
                        (num_samples - 1, active_size),
                        device=device,
                        dtype=torch.float32,
                        generator=generator,
                    )
            else:
                full_noise = source.uniform_noise(
                    (num_samples, int(full_vocab_size)),
                    device=device,
                    generator=generator,
                )
                uniform_noise[row, :num_samples, :] = full_noise.index_select(
                    1, row_active_ids
                )

    return _select_no_cumsum_sparse_tokens(
        uniform_noise,
        active_logprobs,
        active_token_ids,
        samples,
        strategy=strategy,
    )


def ms_pfr_tokens_from_batched_sparse_labels_no_cumsum(
    active_logprobs: FloatTensor,
    active_token_ids: LongTensor,
    labels: list[bytes],
    private_key: bytes,
    num_samples_per_row: list[int],
    device,
    *,
    full_vocab_size: int,
    strategy: str,
    generator=None,
) -> LongTensor:
    """Batched sparse one-shot-clock draft sampler using labels directly."""
    if active_logprobs.dim() != 2:
        raise ValueError("active_logprobs must be a 2D tensor")
    if active_token_ids.dim() != 2:
        raise ValueError("active_token_ids must be a 2D tensor")
    if active_logprobs.shape != active_token_ids.shape:
        raise ValueError("active_logprobs/token id size mismatch")
    n_rows = int(active_logprobs.shape[0])
    if n_rows != len(labels) or n_rows != len(num_samples_per_row):
        raise ValueError("batched sparse PFR label row count mismatch")
    if n_rows == 0:
        return torch.empty((0, 0), device=device, dtype=torch.long)

    samples = [int(m) for m in num_samples_per_row]
    if any(m <= 0 for m in samples):
        raise ValueError("num_samples_per_row must be positive")
    active_token_ids = active_token_ids.to(device=device, dtype=torch.long)
    active_size = int(active_logprobs.shape[-1])
    max_samples = max(samples)
    if _use_stateless_keyed_uniform():
        uniform_noise = _stateless_uniform_from_sparse_labels(
            labels, private_key, active_token_ids, max_samples, device
        )
    else:
        if generator is None:
            generator = torch.Generator(device=device)

        mode = os.getenv("MPFR_SPARSE_NOISE_MODE", "full").strip().lower()
        uniform_noise = torch.ones(
            (n_rows, max_samples, active_size),
            device=device,
            dtype=torch.float32,
        )
        for row, (label, num_samples) in enumerate(zip(labels, samples)):
            row_active_ids = active_token_ids[row]
            generator.manual_seed(_get_seed(label, private_key))
            if mode in {"hybrid", "hybrid_skip_single", "skip_single"}:
                first_full = torch.rand(
                    (1, int(full_vocab_size)),
                    device=device,
                    dtype=torch.float32,
                    generator=generator,
                )
                uniform_noise[row, :1, :] = first_full.index_select(1, row_active_ids)
                if num_samples > 1:
                    uniform_noise[row, 1:num_samples, :] = torch.rand(
                        (num_samples - 1, active_size),
                        device=device,
                        dtype=torch.float32,
                        generator=generator,
                    )
            else:
                full_noise = torch.rand(
                    (num_samples, int(full_vocab_size)),
                    device=device,
                    dtype=torch.float32,
                    generator=generator,
                )
                uniform_noise[row, :num_samples, :] = full_noise.index_select(
                    1, row_active_ids
                )

    return _select_no_cumsum_sparse_tokens(
        uniform_noise,
        active_logprobs,
        active_token_ids,
        samples,
        strategy=strategy,
    )


def _single_ms_pfr_from_logits(
    logits: FloatTensor,
    source: SharedPFRSource,
    device,
) -> tuple[int, FloatTensor]:
    logprobs = F.log_softmax(logits, dim=-1)
    token = ms_pfr_tokens_from_logprobs(
        logprobs,
        source=source,
        num_samples=1,
        device=device,
    )[0]
    return int(token.item()), logprobs


@torch.no_grad()
def build_multi_draft_tree(
    ref_model,
    input_ids: LongTensor,
    root: ContextKey,
    lookahead: int,
    num_drafts: int,
    context_cache: ContextRuntimeCache,
    past_key_values=None,
    max_vocab_size: int | None = None,
    process_logits_kwargs: dict | None = None,
) -> tuple[
    list[list[ContextKey]],
    dict[ContextKey, int],
    dict[ContextKey, set[int]],
    dict[ContextKey, SharedPFRSource],
    dict[ContextKey, any],
]:
    if process_logits_kwargs is None:
        process_logits_kwargs = {}
    if lookahead <= 0:
        raise ValueError("lookahead must be positive")
    if num_drafts <= 0:
        raise ValueError("num_drafts must be positive")
    if input_ids.shape[0] != 1:
        raise AssertionError("only batch_size=1 is supported")

    device = input_ids.device
    levels: list[list[ContextKey]] = [[root]]
    multiplicities: dict[ContextKey, int] = {root: num_drafts}
    draft_sets: dict[ContextKey, set[int]] = {}
    sources: dict[ContextKey, SharedPFRSource] = {}
    past_by_context: dict[ContextKey, any] = {}
    cached_n = cache_len(past_key_values)

    # Mirror InvariantMultiDraftStrategy's incremental decode: keep
    # ``level_cache`` aligned with ``prev_level``; depth d's forward grows
    # it by 1 token to length ``root_len + d - 1``.  Previously this loop
    # fed ``batch_ids[:, cached_n:]`` of length d at depth d, doing
    # ``L(L+1)/2`` token-positions of work per block instead of ``L``.
    level_cache: any = None

    # B1: reuse one torch.Generator across all per-row noise calls.  Each
    # call re-seeds it via ``source.seed()`` so output bytes match the old
    # per-call Generator path (and detection's `_uniform_for_token`).
    shared_gen = torch.Generator(device=device)

    for depth in range(1, lookahead + 1):
        prev_level = levels[depth - 1]
        batch_ids = _batch_from_keys(prev_level, device)
        n_prev = batch_ids.shape[0]

        if depth == 1:
            if cached_n > 0:
                batch_past = _repeat_cache(past_key_values, n_prev)
                input_tokens = batch_ids[:, cached_n:]
            else:
                batch_past = None
                input_tokens = batch_ids
        else:
            prev_prev_level = levels[depth - 2]
            prev_idx_map = {ctx: i for i, ctx in enumerate(prev_prev_level)}
            parent_idx = torch.tensor(
                [prev_idx_map[ctx[:-1]] for ctx in prev_level],
                device=device,
                dtype=torch.long,
            )
            batch_past = _gather_cache_rows(level_cache, parent_idx)
            input_tokens = batch_ids[:, -1:]

        output = ref_model(
            input_tokens,
            past_key_values=batch_past,
            use_cache=True,
            return_dict=True,
            output_attentions=False,
            output_hidden_states=False,
        )
        level_cache = output.past_key_values
        logits = output.logits[:, -1, :]
        logits = process_logits(batch_ids, logits, **process_logits_kwargs)
        if max_vocab_size is not None and max_vocab_size < logits.shape[-1]:
            logits = logits[..., :max_vocab_size]
        logprobs = F.log_softmax(logits, dim=-1)

        next_level: list[ContextKey] = []
        seen_next: set[ContextKey] = set()

        # B3: collect per-row token tensors on GPU first, then a SINGLE
        # ``.cpu().tolist()`` per depth -- previously each row triggered its
        # own CUDA sync, which dominated wall-time at small B because the
        # target-7B forward couldn't hide that latency.
        per_row_tokens: list[torch.Tensor] = []
        per_row_mults: list[int] = []
        for row, context in enumerate(prev_level):
            past_by_context[context] = _select_cache_row(level_cache, row)
            source = context_cache.source(context)
            sources[context] = source
            mult = multiplicities[context]
            per_row_mults.append(mult)
            per_row_tokens.append(ms_pfr_tokens_from_logprobs(
                logprobs[row],
                source=source,
                num_samples=mult,
                device=device,
                generator=shared_gen,
            ))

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
            token_counts: dict[int, int] = {}
            for token in row_tokens:
                token_counts[int(token)] = token_counts.get(int(token), 0) + 1
            draft_sets[context] = set(token_counts)

            for token, count in token_counts.items():
                child = context + (token,)
                multiplicities[child] = count
                if child not in seen_next:
                    next_level.append(child)
                    seen_next.add(child)
        levels.append(next_level)
        if not next_level:
            break

    return levels, multiplicities, draft_sets, sources, past_by_context
