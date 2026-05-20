# Fixed MPFR Engineering Notes

本文档只记录 fixed MPFR 主线的工程优化内容。

这里的 fixed MPFR 指：

- 固定 `L=8, B=8` 的 cumulative MPFR。
- 不做 `budget shaping`。
- 不做 `Path-MPFR`。
- 不做 `value_frontier` / `rate_frontier` / `eta schedule`。
- 不改变 MPFR 的 Poisson arrival / cumulative sum / multiplicity / duplicate collapse 语义。
- target verification 仍然决定最终输出分布，因此 distortion-free 边界不变。

换句话说，fixed MPFR 的优化目标是：

```text
保持原始 MPFR 算法语义不变，
只降低 draft tree construction / target verification / cache handling 的工程开销。
```

## Baseline Semantics

原始 MPFR 的核心流程是：

```text
1. 当前 context 带一个 multiplicity m。
2. 在该 context 下做 cumulative MPFR sampling，采样 m 个 arrivals。
3. 对采样 token 做 duplicate collapse。
4. 每个 unique token 形成 child node。
5. child multiplicity = 该 token 在 m 个 arrivals 中出现的次数。
6. 下一层继续扩展 child nodes。
7. target 侧沿 accepted path 用同一随机对象做 PFR sampling 和 verification。
```

fixed MPFR 的所有工程优化都保留这套语义。

## 1. Cached Block MPFR

优化目标：

```text
减少跨 block 重复 forward。
```

主要改动：

- `target_past_key_values` 跨 block 复用。
- `draft_past_key_values` 跨 block 复用。
- 每个 block 只 forward 相对 cache 新增的 token suffix。
- target 侧对所有 leaves 做一次 batched target forward。
- verification 结束后，根据 accepted path 选择对应 target cache row，并 truncate 到 accepted prefix 长度。

target cache 逻辑大致是：

```text
target forward over all leaves
-> select alive leaf row
-> truncate cache to root_len + accepted_count
-> pass cache to next block
```

收益：

- 避免每个 target verification context 单独 forward。
- 让 target 侧成本主要变成一次 batched forward。

## 2. Array Draft Tree

优化目标：

```text
减少 Python ContextKey tuple / dict / set 在 draft tree hot path 中的使用。
```

旧表示主要依赖：

```text
ContextKey tuple
dict[ContextKey, ...]
set[token]
```

array-tree 表示改为：

```text
token_ids_by_level
parent_rows_by_level
mults_by_level
labels_by_level
child_row_by_depth
cache_by_depth
```

核心索引从：

```text
context tuple
```

改为：

```text
(depth, row)
```

注意：

- 这不是删除 tree。
- 逻辑上仍然是 prefix tree。
- 只是工程表示从 Python context tree 变成 row/depth indexed array tree。

## 3. Row-Based Verifier

优化目标：

```text
让 target verification 直接消费 array-tree 表示。
```

row-based verifier 使用：

```text
draft membership:
draft_sets_by_depth[depth][row]

child transition:
child_row_by_depth[depth][row][token]

source label:
labels_by_level[depth][row]

draft cache:
cache_by_depth[depth] + row
```

verification 状态从：

```text
current_context
```

变为：

```text
current_depth
current_row
current_label
```

收益：

- 减少 accepted path traversal 中的 tuple 拼接。
- 减少 context-based dict lookup。
- 降低 target sampling 阶段的 Python overhead。

## 4. Leaf Token Tensor Target Path

优化目标：

```text
避免 materialize 每个 target leaf 的完整 Python context。
```

旧方式：

```text
leaf_context = root + suffix
```

新方式：

```text
leaf_token_ids: [num_leaves, lookahead]
```

target batch 直接由 tensor 拼接：

```text
root_ids + leaf_suffix_ids
```

配套结构：

- `ArrayDraftTree.leaf_token_ids`
- `first_leaf_by_depth`
- lazy `(depth, row)` target logprob accessor

收益：

- 避免大量 leaf tuple 构造。
- 避免 context-to-leaf prefix scan。
- target forward 输入构造更直接。

这是 fixed MPFR 当前最稳定的一项工程优化。

## 5. Lazy Target Logprobs

优化目标：

```text
target forward 可以一次完成，但 logprobs 不必全部立刻 materialize。
```

当前做法：

```text
logits_all = target forward over leaves
logprobs = lazy_get(depth, row)
```

只有 verification 真正访问某个 `(depth, row)` 时，才处理该位置 logits。

配套 sparse target logprobs：

```text
top_k active logits -> sparse logprobs
```

收益：

- 减少 dense vocab logprob materialization。
- target sample 阶段只处理 accepted path 上实际访问到的位置。

## 6. Batched Sparse MPFR Sampler

优化目标：

```text
减少 draft side PFR sampling 的 per-row Python/source overhead。
```

当 logits processing 使用 top-k 时，draft 侧只在 active support 上做 sparse MPFR：

```text
active_logprobs: [rows, top_k]
active_token_ids: [rows, top_k]
```

并用 batched sampler：

```text
ms_pfr_tokens_from_batched_sparse_labels(...)
```

它直接用：

```text
label + private_key
```

恢复随机流，而不是每行都先构造 `SharedPFRSource` 对象。

重要限制：

- 这里仍然是 cumulative MPFR。
- 不是 no-cumsum。
- 不是 rowwise independent PFR。
- 不是 matrix top-B。

## 7. Hybrid Sparse Noise Mode

当前 fixed MPFR best path 使用：

```text
MPFR_SPARSE_NOISE_MODE=hybrid
```

这个模式在 smoke 和 500-sample 中相对稳定，是 fixed MPFR 当前主线配置之一。

作用：

- 保留 detector-compatible keyed randomness。
- 在 sparse support 上减少不必要的 noise/logprob 工作。

## 8. Disable Output Logprob Materialization

profiling / token-rate 实验中使用：

```text
MPFR_MATERIALIZE_OUTPUT_LOGPROBS=0
```

原因：

- token-rate profiling 不需要保存每个输出 token 的 dense logprob stack。
- 关闭后可避免额外 `torch.stack` 和 dense tensor materialization。

## Current Best Fixed MPFR Result

500 samples，`L=8, B=8`：

```text
fixed MPFR best:
token_rate = 31.4761
AATPS      = 4.1674

invariant reference:
token_rate = 32.7502
AATPS      = 4.0935
```

相对 invariant：

```text
MPFR AATPS 更高，约 +1.81%
MPFR token_rate 更低，约 -3.89%
```

主要瓶颈仍然是：

```text
data-dependent draft tree construction
```

尤其是：

- 每层 frontier 大小动态变化。
- 每个 parent 的 multiplicity 动态变化。
- duplicate collapse 后的 child set 动态变化。
- draft forward batch shape 随树结构变化。
- target leaves 虽然可 batched，但 leaf 数仍由树决定。

## Non-Fixed Experiments Excluded

以下内容不属于 fixed MPFR 主线：

- `MPFR_BUDGET_POLICY=frontier_cap`
- `MPFR_BUDGET_POLICY=value_frontier`
- `MPFR_BUDGET_POLICY=rate_frontier`
- eta schedule
- `MPFR_PROPOSAL_MODE=path`
- `MPFR_PATH_UNIQUE_LEAVES`
- no-cumsum `rowwise_pfr`
- no-cumsum `matrix_topb`
- no-watermark diagnostic
- stateless keyed RNG
- tensor child bookkeeping

这些实验主要用于诊断和 Pareto exploration，目前没有替代 fixed MPFR 作为稳健主线。

## Summary

fixed MPFR 的工程优化可以概括为：

```text
保持 cumulative MPFR 语义不变，
把实现从 Python context tree
逐步改成 cache-aware、array-based、batched、lazy、sparse 的执行路径。
```

当前 fixed MPFR 的优势：

- AATPS 稳定高于 invariant。
- 保持 MPFR 原始 proposal / verification 语义。
- 不引入 budget shaping 带来的 AATPS/token-rate trade-off。

当前 fixed MPFR 的不足：

- token rate 仍低于 invariant。
- 主要差距来自 draft tree 的数据依赖结构和动态 frontier。
- 小规模 Python/tensor micro-optimization 已经很难继续带来稳定收益。
