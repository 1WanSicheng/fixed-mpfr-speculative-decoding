# MPFR / PFR 理论与当前实现笔记

更新时间：2026-05-17

这份文档整理近期关于 Functional Representation、PFR、MPFR、draft tree、target verification、distortion-free 证明以及当前代码实现的讨论。目标是后续做工程诊断和算法优化时，先把理论对象和工程对象对齐，避免把 speculative decoding 里的 target/draft 与 PFR 理论里的 target/reference 混在一起。

## 1. 两套容易混淆的符号

这里有两套“target / draft / reference”语义，必须分开。

### 1.1 Speculative decoding 语义

在 speculative decoding 里：

```text
P_c(v) = target model 在 context c 下的 token 分布
D_c(v) = draft model / ref_model 在 context c 下的 token 分布
```

工程代码中通常命名为：

```python
model      # target model，大模型
ref_model  # draft model，小模型
```

当前主要实验配置大致是：

```text
target model = Qwen2.5-7B-Instruct
draft model  = Qwen2.5-0.5B-Instruct
```

所以当前工程实验不是 target 和 draft 用同一个模型。

### 1.2 PFR 理论语义

PFR 里也会说 target distribution 和 reference/base measure。这里的含义是：

```text
P = 希望最终采样得到的目标分布
Q 或 μ = 构造 Poisson points 时使用的 reference/base measure
dP/dQ = P 相对于 Q 的密度比
```

这套 `P/Q` 不是 speculative decoding 里的大模型/小模型。

在一般 PFR 理论中，如果 Poisson point 的 mark 来自 base measure `Q`，那么选择规则通常写成：

```text
Y = argmin_i T_i / (dP/dQ)(X_i)
```

有限词表上，如果：

```text
P(v) = p_v
Q(v) = q_v
```

则：

```text
dP/dQ(v) = p_v / q_v
```

对应 score：

```text
T_v / (p_v / q_v)
```

但当前代码没有使用 speculative draft distribution 作为 PFR base measure，也没有显式使用 `p_v / q_v`。当前代码使用的是 finite-vocab exponential race 写法，等价于：

```text
base measure = counting measure over vocab / active support
dP/dμ(v) = p_v
score = E_v / p_v
```

这就是为什么代码里看起来 draft 和 target 两边都只是把各自的 softmax 概率放进同一个 PFR sampler，而没有显式 `dp/dq`。

## 2. Functional Representation 是什么

给定条件分布：

```text
Y | X = x ~ P_{Y|X=x}
```

functional representation 的思想是：把随机通道表示成“外部随机源 + 确定函数”：

```text
Z independent of X
Y = F(X, Z)
Law(Y | X=x) = P_{Y|X=x}
```

在语言模型生成里，context `c` 给定后，target model 给出一个分布：

```text
p(. | c)
```

这个分布只说明 token 的 law，不说明这一次具体采到哪个 token。functional representation 把采样写成：

```text
Y_c = F(p(. | c), Z_c)
```

其中随机性全部来自外部随机对象 `Z_c`，而输出由分布和随机源确定。

### 2.1 已经有分布了，为什么还需要构造 `F(p, Z)`

因为分布 `p(. | c)` 只给边缘分布，不给以下内容：

```text
1. 这一次实际采样的 realization；
2. 不同分布之间的联合关系；
3. draft 和 target 的随机性如何对齐；
4. 接受事件对应 target 采样里的什么事件。
```

functional representation 的价值不是“没有分布所以要构造分布”，而是：

```text
把 stochastic kernel 变成 deterministic map + exogenous randomness
```

这样可以清楚地讨论：

```text
Y_draft  = F(D_c, Z_c)
Y_target = F(P_c, Z_c)
```

同一个 `Z_c` 让 draft 和 target 的输出被放在同一个概率空间里，这就产生了一个明确的 coupling。

## 3. 为什么共用 `Z_c` 会产生 coupling

coupling 的定义是：给两个分布 `p` 和 `q`，构造一对随机变量：

```text
Y_p ~ p
Y_q ~ q
```

并且这两个随机变量定义在同一个概率空间上，那么它们的联合分布：

```text
Law(Y_p, Y_q)
```

就是 `p` 和 `q` 的一个 coupling。

如果写成：

```text
Y_p = F(p, Z_c)
Y_q = F(q, Z_c)
```

那么 `Y_p` 和 `Y_q` 都是同一个随机对象 `Z_c` 的确定函数，所以天然有联合分布：

```text
Law(F(p, Z_c), F(q, Z_c))
```

这个联合分布的两个 marginal 分别是 `p` 和 `q`，因此它就是一个 coupling。

如果使用两个独立随机源：

```text
Y_p = F(p, Z_p)
Y_q = F(q, Z_q)
```

那也是一种 coupling，接近 independent coupling。但它通常不是好的 speculative coupling，因为当 `p = q` 时，两个独立样本仍然经常不相等。

shared functional representation 的关键好处是：

```text
如果 p = q，则 F(p, Z_c) = F(q, Z_c)，接受率为 1。
```

independent coupling 下，如果 `Y_p` 和 `Y_q` 独立，则：

```text
P(Y_p = Y_q) = sum_v p_v q_v
```

当 `p = q` 时：

```text
P(Y_p = Y_q) = sum_v p_v^2
```

这个值通常远小于 1。因此 independent coupling 可以做成分布正确，但没有好的加速价值。

## 4. Distortion-Free 证明为什么喜欢 functional representation

对 ERSD / PFR / MPFR 这类算法，一个干净的证明路径是：

```text
在 context c 下，定义 target functional sample:

Y_target(c) = F(P_c, Z_c)

只要 F 对任意分布 P_c 都满足:

F(P_c, Z_c) ~ P_c

那么如果算法最终输出的 token 等于这个 target functional sample，
输出就保持 target distribution。
```

这可以做归纳：

```text
假设当前 context c 的历史分布已经等于 target model generation 的历史分布。

取新的独立随机源 Z_c。

定义:
Y_c = F(P_c, Z_c)

由 functional representation:
Y_c ~ P_c

如果算法输出 Y_c，则下一步 context 仍然服从 target generation 的历史分布。

重复该过程，整条序列服从 target model 分布。
```

因此 distortion-free 的核心不是“draft token 自己服从 target 分布”，而是：

```text
实际写入序列的 token 必须等价于 target functional sample。
```

### 4.1 independent coupling 下相等时能不能接受

如果真的同时采了：

```text
Y_q ~ q
Y_p ~ p
Y_q independent of Y_p
```

并且规则是：

```text
if Y_q == Y_p:
    output Y_q
else:
    output Y_p
```

那么输出总是等于 `Y_p`，所以分布是正确的。

但这没有好的加速意义，因为你已经采了 target sample。而且 accepted tokens 的条件分布是：

```text
P(Y_p = v | Y_p = Y_q)
= p_v q_v / sum_u p_u q_u
```

这个条件分布一般不等于 `p_v`。真正保证 correctness 的是整体输出规则等价于输出 target sample，而不是“被接受的 draft token 条件分布本身就是 target”。

shared PFR coupling 的优势是：

```text
draft 不是独立地猜 target；
draft 是在同一份 randomness 下尝试复现 target functional sample。
```

当 draft distribution 接近 target distribution 时，共用 `Z_c` 会显著提高相等或命中的概率。

## 5. 单步 PFR：finite-vocab exponential race

在有限词表上，若目标分布是：

```text
p_v = P(Y = v)
```

对每个 token 生成独立噪声：

```text
E_v ~ Exp(1)
```

定义 arrival time：

```text
T_v = E_v / p_v
```

然后：

```text
Y = argmin_v T_v
```

关键性质是：

```text
P(Y = v) = p_v
```

因为：

```text
E_v / p_v ~ Exp(rate = p_v)
```

多个 exponential clocks race 时，某个 clock 最早到达的概率等于它的 rate 除以总 rate：

```text
P(v earliest) = p_v / sum_u p_u = p_v
```

因此单步 PFR 在有限词表上就是 exact categorical sampler。

注意排序对象不是原始 noise `E_v`，而是：

```text
T_v = E_v / p_v
```

也就是由 noise 和分布共同构造出来的 arrival time。

## 6. MPFR 为什么需要 cumsum

MPFR 不是“做 B 次独立的一步 PFR”，也不是“只看每个 token 的第一次 arrival，然后取前 B 个”。

MPFR 的理论对象是：

```text
每个 token v 对应一个 rate = p_v 的 Poisson process。
把所有 token 的 Poisson processes superpose 到一起。
取全局最早的 B 个 arrivals。
```

对每个 token `v`，Poisson process 的 inter-arrival waiting times 是：

```text
W_{v,1}, W_{v,2}, ... ~ Exp(rate = p_v)
```

如果用 `Exp(1)` 噪声写：

```text
W_{v,k} = E_{v,k} / p_v
```

第 `k` 次 arrival 的绝对时间是 inter-arrival times 的累积：

```text
T_{v,k}
= W_{v,1} + ... + W_{v,k}
= (E_{v,1} + ... + E_{v,k}) / p_v
```

这就是代码里的：

```python
arrival_times = torch.cumsum(exp_interarrival, dim=arrival_dim) / probs
```

`cumsum` 不是工程细节，而是 Poisson process arrival time 的定义。

## 7. MPFR 的 top-B 应该怎么理解

正确理解是：

```text
给每个 token v 构造一串 arrival times:

T_{v,1}, T_{v,2}, ..., T_{v,k}

然后把所有 token、所有 arrival index 放在一起全局比较，
取最早的 B 个 arrivals。
```

也就是对集合：

```text
{ T_{v,k} : v in vocab, k = 1,2,3,... }
```

做全局排序，取前 `B` 个。

它不是：

```text
只对所有 token 的第一次 arrival T_{v,1} 取前 B 个
```

因为这样每个 token 最多出现一次，无法表示同一个 token 在 Poisson process 中重复 arrival。

它也不是：

```text
第 1 次 arrival 层里取最小；
第 2 次 arrival 层里取最小；
...
第 B 次 arrival 层里取最小。
```

因为全局第二个 arrival 可能是另一个 token 的第一次 arrival，也可能是某个 token 的第二次 arrival。正确的是全局排序。

代码里的模式：

```python
exp_interarrival = -log(U)                     # shape: (K, V)
arrival_times = cumsum(exp_interarrival, 0) / probs
topB = topk(arrival_times.flatten(), B, largest=False)
```

就是在构造二维集合 `T_{v,k}` 并做全局 top-B。

## 8. 每个 token 需要构造多少次 arrival

理论上每个 token 的 Poisson process 有无限 arrival sequence：

```text
T_{v,1}, T_{v,2}, ...
```

但如果只需要全局最早的 `B` 个 arrival，那么每个 token 最多需要前 `B` 次 arrival。

原因是：

```text
在全局前 B 个 arrivals 里，
任何一个 token 最多也只能出现 B 次。
```

因此精确计算全局前 `B` 个 arrivals 时：

```text
K = B
```

就足够。

在 draft tree 的某个节点，如果这个节点的 multiplicity 是 `m`，表示这个 context 下只需要延展 `m` 条 arrival budget，那么该节点只需要：

```text
K = m
```

不需要构造 `B` 次。

这也是 multiplicity 的一个核心意义。

## 9. 为什么 no-cumsum 的 matrix top-B 不是 MPFR

如果直接生成矩阵：

```text
T_{k,v} = E_{k,v} / p_v
```

然后 flatten 排序取前 `B` 个，这表示的是：

```text
每个 token 有 B 个一次性 clocks。
```

但 MPFR 需要的是：

```text
每个 token 有一个持续 renewal 的 Poisson process。
```

真正的 Poisson process 中，如果 token `v` 到达了一次，之后它还会继续以 rate `p_v` 产生下一次 arrival：

```text
T_{v,2} = T_{v,1} + W_{v,2}
```

而 no-cumsum finite-clock 方案里，某个 token 用掉一个 clock 后，它剩下的 finite clocks 变少，后续竞争结构发生变化，不再等价于同一个 Poisson process 的 ordered arrivals。

所以：

```text
no-cumsum matrix top-B 可以作为 proposal variant，
但不是严格的 MPFR/PFR renewal process。
```

如果 target verification 仍然输出 target PFR sample，它可以保持 distortion-free；但它不再是 MPFR 的理论对象，也可能破坏接受率和 AATPS。

## 10. Multiplicity 是什么

MPFR 的前 `B` 个 arrivals 允许同一个 token 重复出现。例如：

```text
[A, C, A, B, A, D, C, E]
```

如果 draft tree 直接保留每个 arrival，就会出现多个完全相同的 child context：

```text
c + A
c + A
c + A
```

树结构可以把相同 child 合并：

```text
A: multiplicity 3
C: multiplicity 2
B: multiplicity 1
D: multiplicity 1
E: multiplicity 1
```

这里 multiplicity 表示：

```text
这个 child context 收到了多少条 arrival budget / draft particles。
```

下一层扩展时，child context `c + A` 不只扩展 1 个 arrival，而是扩展 3 个 arrivals：

```text
K = multiplicity(c + A) = 3
```

所以 multiplicity 不是额外改变算法分布的 heuristic，而是 tree compression 后保留 MPFR arrival budget 的必要 bookkeeping。

## 11. 当前代码中 draft tree 怎么选取

当前实现中，draft tree 使用 speculative draft model / ref_model 的分布做 MPFR proposal tree。

在 context `c` 下：

```text
D_c(v) = draft model distribution
```

draft tree 使用：

```text
T^draft_{v,k}
= (E_{c,v,1} + ... + E_{c,v,k}) / D_c(v)
```

然后在该 context 下取最早的 `multiplicity(c)` 个 arrivals，得到 children。

如果多个 arrivals 对应同一个 token，则合并 child，并把出现次数加到 child multiplicity。

工程逻辑可以概括为：

```text
1. 对当前层所有 contexts 批量跑 draft/ref_model forward；
2. 得到每个 context 的 draft logits；
3. 经 temperature/top-k 等 logits processing 得到 draft distribution；
4. 对每个 context 使用 keyed source 生成 PFR noise；
5. 用 MPFR cumsum + top-k arrivals 得到 child tokens；
6. 合并重复 child，记录 multiplicity；
7. 进入下一层，直到 lookahead 深度。
```

这里 PFR 的目标分布是：

```text
PFR target distribution = D_c
```

但 PFR 的 base/reference measure 是：

```text
counting measure / active top-k support
```

而不是 `D_c` 自己。

## 12. 当前代码中 target verification 怎么选取

target verification 使用 speculative target model / model 的分布做 PFR exact target sample。

在 context `c` 下：

```text
P_c(v) = target model distribution
```

target side 使用：

```text
Y_target(c) = argmin_v E_{c,v} / P_c(v)
```

也就是 first-arrival PFR sample。

multi-draft verification 逻辑是：

```text
从当前真实 context c 开始：

1. 用 target model 在 c 下得到 P_c；
2. 用和 draft tree 同一个 context source Z_c 采 target PFR token；
3. 如果 target token 在 draft tree 的 children set 中：
       接受该 token，进入 child context；
   否则：
       输出该 target token，当前 block 结束；
4. 重复直到 lookahead 深度或遇到 rejection/eos；
5. 如果整段都接受，可以额外采一个 target bonus token。
```

这里 target verification 的 distribution-free / distortion-free 来源是：

```text
每个实际输出的 token 都是 target distribution P_c 下的 PFR sample。
```

draft tree 只影响能否提前覆盖这个 target sample，进而影响接受长度和 token rate，不改变 target sample 本身。

## 13. draft 和 target 如何共享随机源

对同一个 context `c`，draft tree 和 target verification 必须使用同一个 PFR source：

```text
Z_c = source(private_key, label(context c))
```

draft side：

```text
Y_draft arrivals = F_MPFR(D_c, Z_c)
```

target side：

```text
Y_target = F_PFR(P_c, Z_c)
```

同一个 `Z_c` 建立了 draft distribution 和 target distribution 的 coupling。

如果 target sample 落在 draft children 中，说明：

```text
在同一份 context randomness 下，
draft proposal tree 覆盖了 target functional sample。
```

因此可以接受该 token 并继续沿树向下验证。

## 14. top-k / top-p 与 distortion-free 的关系

当前实验配置常见为：

```text
top_k = 50
top_p = 1.0
temperature = 1.0
```

这意味着 PFR/MPFR 实际拟合的不是 raw full-vocab model distribution，而是 logits processing 后的分布：

```text
processed distribution = top-k masked logits + temperature 后的 softmax
```

因此 distortion-free 应该精确表述为：

```text
相对于 processed target distribution distortion-free。
```

如果要相对于 raw model full-vocab distribution distortion-free，需要：

```text
top_k = 0 或 disabled
top_p = 1.0
temperature 与目标采样定义一致
```

另外，如果显式使用 `dP/dQ` 并把某个模型分布作为 base measure，需要 domination 条件：

```text
Q(v) > 0 whenever P(v) > 0
```

top-k 后这个条件很容易被破坏，因为 target top-k 里的 token 可能不在 draft top-k 里。因此当前 counting-measure finite-vocab 实现更稳。

## 15. 当前代码对应关系

关键代码位置：

```text
experiments/_shared.py
    _run_mpfr_torchgen_cached(...)
    finite_multi_draft_pfr_cached_sample_generator(
        model=target,
        ref_model=draft,
        ...
    )

MPFR_spec/mpfr_batched_torchgen_cached.py
    build_draft_tree_torchgen(...)
        使用 ref_model 构造 draft tree

    mpfr_batched_torchgen_cached_block(...)
        使用 model 做 target verification

accuwm/multi_draft_utils.py
    ms_pfr_tokens_from_logprobs(...)
    ms_pfr_tokens_from_sparse_logprobs(...)
    ms_pfr_tokens_from_batched_sparse_logprobs(...)
        内部核心都是:
        exp_interarrival = -log(U)
        arrival_times = cumsum(exp_interarrival) / probs
        topk arrival_times
```

当前实现可以抽象成：

```text
draft tree:
    PFR target distribution = speculative draft model D_c
    PFR base measure = counting measure / active support
    sampler = MPFR, potentially multiple arrivals

target verification:
    PFR target distribution = speculative target model P_c
    PFR base measure = counting measure / active support
    sampler = PFR first arrival

coupling:
    same context label -> same source Z_c
```

## 16. 重要结论

1. Functional representation 不是为了重新定义分布，而是为了把采样写成：

```text
Y = F(p, Z)
```

从而定义 realization、coupling 和 distortion-free 证明路径。

2. 共用 `Z_c` 会产生 joint coupling，因为 draft 和 target output 都是同一个随机对象的确定函数。

3. independent coupling 也可以构造正确的输出规则，但接受率通常很差；shared PFR coupling 的工程价值是当 draft 接近 target 时提高命中概率。

4. 单步 PFR 在有限词表上是 exponential race：

```text
Y = argmin_v E_v / p_v
```

5. MPFR 是 marked Poisson process 的前 `B` 个 ordered arrivals，不是 B 次独立 race。

6. `cumsum` 是 Poisson process arrival time 的定义：

```text
T_{v,k} = (E_{v,1} + ... + E_{v,k}) / p_v
```

7. MPFR 的 top-B 是对所有 `(v, k)` 的 arrival times 做全局排序，不是只看第一次 arrival 的 top-B，也不是每个 arrival index 做 local sort。

8. 为了取全局前 `B` 个 arrival，每个 token 只需要构造前 `B` 次 arrival；在 tree node 中只需要构造 `multiplicity` 次。

9. multiplicity 是 MPFR tree compression 的必要 bookkeeping，表示合并重复 child 后该 child 持有多少 arrival budget。

10. 当前代码没有显式 `dp/dq`，因为有限词表实现等价于使用 counting measure 作为 PFR base measure。

11. 当前 draft tree 拟合的是 speculative draft model distribution；target verification 拟合的是 speculative target model distribution。

12. distortion-free 来自 target verification 侧：实际输出 token 是 target PFR functional sample；draft tree 只决定能否提前覆盖它。

## 17. 后续工程分析时的检查清单

做 MPFR token rate / AATPS 分析时，建议先确认：

```text
1. draft distribution D_c 和 target distribution P_c 是否使用一致的 logits processing 配置；
2. target/draft 是否共享同一个 context label 和 source Z_c；
3. top-k/top-p 是否改变了 claims 的目标分布；
4. MPFR sampler 是否使用 cumsum arrival times，而不是 no-cumsum finite clocks；
5. multiplicity 是否正确传递到下一层；
6. draft tree 的 Python set/dict bookkeeping 是否成为 token rate 瓶颈；
7. target verification 是否只 materialize 必要的 target contexts；
8. no-watermark 与 watermark path 是否保持相同采样语义，只改变 source 生成方式；
9. 若尝试 `dP/dQ` 版本，是否满足 support/domination 条件；
10. 若改变 draft proposal 但 target verification 不变，distortion-free 可以保留，但 AATPS 可能显著变化。
```

