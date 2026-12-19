# vLLM-Ascend · `hisparse_resolve_residency`（HiSparse Lookup）第一阶段执行任务书

**唯一优化目标是 vLLM-Ascend 的 `torch.ops._C_ascend.hisparse_resolve_residency`，目标平台为 Ascend 950DT。** 本文后续所有“Lookup”“Lookup 算子”“Lookup kernel”和 `lookup_us` 均指该算子。它接收 Indexer 已选出的逻辑 Top-K，解析 Resident / Hot 命中，给 Miss 分配 Hot Slot，生成物理索引及换入计划，并原位更新 DGI、LRU 等状态。

**明确改动边界。** 主要修改 `vllm-ascend/csrc/attention/hisparse_resolve_residency/op_kernel/hisparse_resolver_kernel.h` 中的 A5 SIMT 函数 `resolve_vf`。本轮不修改上游 Top-K/Indexer、下游 `hisparse_gather_compact` 及其 `gather_rows_kernel`、`hisparse_gather_plan` 或 Attention。`hisparse_resolver_validate_scratch` 仅做容量校验。性能表的 `lookup_gather_us` 从该 Lookup 开始计到原 compact Gather 完成。

### 实施前核对目标算子的调用链

以下路径相对 vLLM-Ascend 仓库根目录。表中各层是同一个目标的不同入口。

|层级|应定位的符号|参考文件|
|---|---|---|
|Python 适配层|`HiSparseNPUOps.hisparse_resolve_residency` → `_resolve` → `workspace.native.hisparse_resolve_residency(...)`|`vllm_ascend/hisparse/cache_ops.py:37,135,254–290`|
|Torch 注册与分发|`_C_ascend::hisparse_resolve_residency`，`PrivateUse1` → `vllm_ascend::hisparse::resolve_residency`|`csrc/torch_binding.cpp:2932–2938`|
|ACLNN 调用|`aclnnHisparseResolveResidency`|`csrc/attention/hisparse_resolve_residency/hisparse_resolve_residency_torch_adpt.h:57,106`|
|算子注册|`HisparseResolveResidency`，`OP_ADD(HisparseResolveResidency)`|同一算子目录的 `op_host/hisparse_resolve_residency_def.cpp:10,81`|
|设备入口|`hisparse_resolve_residency(...)` → `asc_vf_call<resolve_vf<true>>` 或 `resolve_vf<false>`|同一算子目录的 `op_kernel/hisparse_resolve_residency.cpp:102–188`|
|实际算法|`resolve_vf<kQualified>`，本轮参数优先核对 `resolve_vf<true>`|同一算子目录的 `op_kernel/hisparse_resolver_kernel.h:155` 起|

先核对当前部署分支的注册、加载路径及实际执行分支。在报告中附上 **Torch 全名、设备 kernel 名、命中特化及时间线证据**。如果现场符号发生重命名，沿上述链路确认相同输入输出和职责，避免仅凭 “Lookup” 关键词选择目标。

## 执行要求

请在现场已有的 vLLM-Ascend 优化分支直接修改代码、编译、差分验证、测量并交付结果。只收到本文即可实施。此前的独立评审和重设计文档可供查阅，本阶段范围以本文为准。

## 1. 任务范围与交付顺序

**保持一次 Lookup 调用和原来的 Gather 调用。** 本阶段把 Lookup 限定为单设备 kernel。允许在 kernel 内按阶段复用 UB 和安排线程。保留公开 Torch schema、所有必需输出、精确 LRU、错误行为及完成时机。DGI、LRU 和需要的内部状态必须在这次 Lookup 内完成更新，计入完整时延。不新加辅助 kernel、独立准备或维护算子、后台流和 CPU 逐步同步。不改 Gather 或 Attention。

**本轮性能验收固定为 950DT SIMT、MTP3、H=10240、TOP-K=2048、L=131072（128K）、块长 128。BS 取 1、2、4、8、16、24、32，Hit Ratio 取 70%、80%、90%、95%，每个待比较版本都跑完整的 7×4=28 个组合。** 见第 6.3 节。

MTP3 按 3 个推测 Token 加 1 个验证位置计，每个请求连续 Q=4 行，N=4×2048=8192，主测每请求 maxUnionRows=8192，整批共 4×BS 行。每批一次 Lookup 处理全部请求，后接原 Gather。第一版针对非压紧 Attention、三张 swap 齐全的路径。先记录真实流量中形状与分支命中率。若现场主要为 C8 压紧，保留压紧语义并单列结果，不把走回退的样本当作快路径。

|顺序|任务|交付要求|
|---|---|---|
|B0|现场最优版本，保留已有效的计数融合、扫描融合和列表预取|保存原 SHA、现有未提交改动、同一组可回放输入和基线数据|
|B1|单 kernel 内完成旧 Hot 查询、只对 Miss 去重、选槽、地址及状态更新|现场已有这条路径就复用。没有时按第 3 节实现，单独测建立旧索引的成本|
|R0|在 B1 上做稳定顺序的 Miss 压紧|首要实验。对照 B1 直插，并单独与 B0 比完整时间|
|R1|在 B1 上单独测试跨步前缀复用|只在真实输出所有权、版本与实测位置稳定性符合条件时启用。缺失条件时交付证据，继续 R0|
|组合|只组合已通过正确性且单独有收益的项|保留原路径回退。不能因某一小段加速就默认启用|

暂缓 Frontier、异步 Maintain、Safe、Split-2 多核分写及旧版 Paged Bitmap。单算子允许多核，这一轮先隔离算法收益与多核调度成本。上一轮约 20% 是用户报告的现场结果，需在同一口径下复测。没有设备时完成可实现的代码与本地验证，说明具体缺口，设备数据留空。

### 1.1 源码位置

本地参考 SHA 为 `e70326f9a024fa516c54816ff35e5436537e4145`，现场以函数名定位，不覆盖已有优化。原生算子目录为 `csrc/attention/hisparse_resolve_residency/`。

|文件|要核对和修改的内容|
|---|---|
|`op_kernel/hisparse_resolve_residency.cpp:123–188`|本例满足 `topk=2048`、`hotSlots=10240`、三个块长均为 128，若 tiling 的 `hashSize=16384`，参考实现进入 `resolve_vf<true>`。在实际命中分支上改，记录每个 BS 的实际分发，保留原通用及非目标 SoC 路径|
|`op_kernel/hisparse_resolver_kernel.h::resolve_vf`|155–269 分组与有效行，282–335 翻译及计数，336–398 哈希和保护，399–452 LRU 及容量，453–529 选槽和更新，530 起地址、mask、stats|
|`op_kernel/resolver_scratch.h` 和 `op_host/hisparse_resolve_residency_tiling.cpp:197–221`|按阶段计算对齐后的 UB 峰值，保留 DCache 预留，核验实际 `SetLocalMemorySize`、编译器溢出和回退分支上界|
|`csrc/torch_binding.cpp:2932–2942` 和算子 Torch adapter|保留原接口和原地写约定。若需要额外持久数据，先证明能够由已有 owner 持有并安全传入，否则关闭依赖它的特化|
|`vllm_ascend/hisparse/cache_ops.py:45–66,254–372`|`workspace.first_refs` 是 resolved 的缓冲。核对所有权与复用时机，保持 `hisparse_gather_compact(host_cache, hot_cache, swap_host, swap_device, swap_counts)` 原样|
|`vllm_ascend/ops/triton/hisparse.py:133–157`|只核对真实 Gather 按每行有效数读取的条件。两张计划写真实物理行号，不能传内部 Slot 或 ticket|

### 1.2 每请求和整批的边界

- 本地参考的 `tests/ut/models/qwen4_exp/test_hisparse.py::test_mtp3_graph_capture_keeps_verification_tokens_in_decode` 使用 `query_len=4`。主测每个请求均为有效的 4 行，`rows=valid_rows=4*BS`。动态接受长度、padding 和混合请求另测回归。
- 主测令 `requests=repeat_interleave(arange(BS),4)`，`states=arange(BS)`。每个请求对应独立 DGI/LRU 状态和不重叠的可写 Hot 物理区。另测非恒等 state 映射。各请求的保护、去重、选槽、统计及跨步凭证均独立。UB 按请求所在的工作核计算，不把 BS 个请求合成一张 Hash 表。
- logical、output、resolved、非压紧 attention、swap_host、swap_device 的逻辑形状均为 `[4*BS,2048]`，swap_counts 为 `[4*BS]`。主测 DGI/LRU 为 `[BS,10240]`，hot_table 每请求 80 列，source、resident 每请求或状态 1024 列。遵循现场 dtype、行跨度和有效范围。
- 组首 `first=4*b` 仅用于主测的连续布局。生产中依据 requests 确认组边界。保留各请求 leader 的职责和其他行的原退出语义，允许不同请求由不同 AIV 在同一次 kernel 内处理。对 BS>1 禁止 Python 循环逐请求发 Lookup 再将耗时相加。

## 2. 正确性合同

用 `p=(row-first)*K+col` 定义顺序。每请求 `N=8192`，`0≤p<8192`。先按原逻辑独立翻译 source、resident，再按原优先级分类。Resident 可有效而 Host 无效，resolved 也可能在 Resident 命中时有效。不得用一次判定互相替代。

|符号|含义|
|---|---|
|C|有效 Host 且没有 Resident 的引用数，包含旧 Hot 命中|
|D|这 C 个引用中旧 Hot 没有的引用数，含重复|
|M|D 中不同 Host 数，等于实际搬运行数|
|J|旧 DGI 中被本步引用保护的 **Slot 数**，通用情形含全部副本|
|P、F|按旧 LRU 从最老到最新，分别抽取被保护和未保护槽，均保持相对顺序|
|U|按 p 首次出现顺序排列的不同 Miss Host|

精确结果由下列等式确定。

```text
victim[r]        = F[r]                           0 <= r < M
swap_host[r]     = U[r]
swap_device[r]   = hot_table[request, victim[r] / 128] * 128 + victim[r] % 128
swap_counts[q]   = clamp(M - q*K, 0, K)            q 为组内行号
DGI'[victim[r]]  = U[r]
LRU'             = F[M:] ++ F[:M] ++ P
stats           += (C-M, M)
```

所有除法在非负整数上取整。实际计划下标为 `first*K+r`，第 q 个组内计数写 `swap_counts[first+q]`。所有状态写入依据该请求的 state 索引。旧 Hot 若有副本，原 kernel 保护每一份、返回最小 Slot。仅第一个 Miss 位置置 `miss_mask=1`，重复引用共用同一物理地址。C=0 不动状态。M=0 且 C>0 仍可能重排 LRU。有效行 counts 与 swap_counts 分开算。

## 3. B1 的前提与实现

**必须先区分 Cold 和真正的 Miss。** 参考版本先为所有 Cold 建联合表，再扫 DGI 得到 Hit。此时在联合表入口压紧 Cold，不能复现仅压紧 Miss 的效果。如果基线尚无按 Host 查 Hot Slot 的能力，先搭建并测量下面的 B1，不能在原 Hash 前假设 oldHit 已经存在。

1. 如果现场已有经过验证的反向索引，直接读取稳定旧版本，并沿用其初始化及失效协议。否则先试仅本次调用有效的 UB 反向表。下面给出一个无需持久状态的工程起点，设备成本未知。
2. 在确定存在 Cold 后，分阶段读取旧 DGI。用 int32 的 hostKeys[16384] 和 slotValues[16384] 建立 Host→Slot 反查，空键 -1，忽略负标签。按真实物理 Host 判等。先初始化所有 value，再用 CAS 抢空键并为同键归约最小 Slot。发现多个不同槽对应相同 Host 时，在任何持久写入前全 block 一致切回 B0 保护所有副本。反向表负载率最高 10240/16384=62.5%，Miss 表最多 8192 个不同键，负载率不超过 50%，记录长探测尾部，设置试验探测上限，超限重走原版。
3. 分类时对每个 p 生成一个 int32 中间值。非负表示真正 Miss 的 Host，负值编码已命中 Slot 或旁路。建立 320 个 uint32 的保护字 B（1280 B）。四行全部查询完、线程同步后才能退役旧反向表。DGI 旧标签在此阶段保持不变。Resident 和无效按原有行为处理。若在原翻译阶段已写 resolved，可复用它，核算任何 GM 重读。
4. 在原反向表的 UB 空间上另建 Miss 表。B1 按原位置直插，R0 按压紧后顺序插入。物理 Host 可能远大于 17 位，直接使用独立 int32 key 与 value 数组。只有经过严格归一化的 17 位键才可与 14 位位置打包。禁止截断物理 Host。value 的最早位置由同键 atomic_min 确定。查获桶号后可把对应中间值改存 ticket。冻结首位置掩码后再用 value 存最终 Slot。
5. 获取所有保护位及不同 Miss 数，按 `J+M>maxUnionRows` 或 `M>H-J` 保留原错误路径。容量通过后按第 2 节等式分配槽和更新状态。建议对旧 LRU 做一次稳定分区，直接用 free rank 得到 victim 与最终排列。不要在仍要读旧 LRU 时原位覆盖。若沿用 W=2048 窗口不足则按序补扫，最终仍须完整写回精确 LRU。每个请求只对共享 stats 原子累加一次 `(C-M,M)`，整批核验所有请求的增量之和。
6. UB 预算按实际存活期测算。两张 16384 项 int32 表为 128 KiB，每请求 N 个 int32 中间值为 32 KiB。额外考虑位图、描述符、小表、归约和对齐。冻结并完成最后一次 key 读取后可复用 key 区存 LRU 临时数据，保留活跃的 value 与 ticket。任何阶段超过可用量都保留原路径，禁止越界或以额外 kernel 规避。单独评估 B1 的建表与全量状态成本，它完全可能慢于 B0。

## 4. R0 稳定压紧 Miss

1. 翻译和旧集合检测后，每 32 个位置对 `cold && !oldHit` 做 ballot。每请求 256 个字记为 Dmask。记录有效键到 `keyByP[p]`。计数 D 和含 Miss 的组数 G。都为 0 时省去建表。若已有数据表明位置连续或 D 很大，可在进入这个实验版本之前直接选普通版。
2. 对各字的 popcount 作一次 exclusive scan。每个置位的原始位置 p 对应 `j=base[p>>5]+popcount(Dmask[p>>5] & (bit-1))`。写 `pos[j]=p`，保持 p 严格递增。所有线程完成后，下一阶段只执行 `ceil(D/512)` 轮。队列不得经 GM 往返。
3. 用连续 j 读 `keyByP[pos[j]]` 插入原桶，同键 value 取最小 j，记录 `ticket[j]`。原先同 key 最小 p 与这里最小 j 对应相同引用。不能用无序 atomic_add 抢队列下标后直接取最小 j。冻结 owner 后在紧凑序列做首 Miss 扫描。按首 j 顺序写 swap 两张表和 DGI，位置型输出写回 `p=pos[j]`。重复引用使用自己的 ticket，诊断 mask 仍只有最早原位置为 1。
4. 首版以 D≤4096 试验。pos 和 ticket 各用 uint16[4096]，合计 16 KiB。可将 ticket 就地写回 keyByP 对应的中间值以省去 8 KiB。256 个掩码和偏移各按 32 位计共 2048 B。检查实际 UB 预算、寄存器溢出和阶段复用。D 超限时直接按原 p 处理，可在各自 key 读出后用同一 32 位单元保存 ticket。若设备内存不够则关闭特化。生产版仍保留现场适配器与非目标分支。
5. 先固定路径做 A/B。若测得有益，建议初始选择条件为 `0<D≤4096` 且 `G≥2×ceil(D/32)`，再按设备结果校准。这个阈值是实验起点。切换本身有代价，必须加入总计时。高换入和原本连续的样本优先直插。优先比较完整的“分类、压紧、建表、分配和回填”时间，不单测内层循环。

额外覆盖 D=0、1、31、32、33、4095、4096、4097、N，末列才命中最老 Slot，跨 4 行大量重复及跨请求相同 Host 的独立处理，Host 页离散且相同物理页有多个逻辑别名。压紧节省的是活跃线程组和分支开销，物理探测总次数可能不变，CAS 可能增加。旧几何下的 CPU 探测轮数不用于本轮性能预估。按第 6.3 节重新测量。

## 5. R1 严格前缀复用，仅在合格时做

### 5.1 为什么可行

设旧 LRU 按最老到最新排列。F 是未保护子序列，P 是命中子序列，J 为 P 长度，M 为唯一 Miss 数。参考 kernel 的新顺序为

```text
F[M:] ++ F[:M] ++ P
```

后两段正是当前步新换入和原已命中的槽。本轮主测在每请求 `maxUnionRows=N=8192` 时，成功步有 `J+M≤8192`，所以旧步使用的 Cold 槽都位于下一步 LRU 最后至多 8192 项，不会出现在最老的 `H-N=2048` 项里。其他形状或容量配置必须重新验证该界。更强的事实是，若下一步仍引用同一合法 Cold Host，期间状态没有被其他写者改动，它在下一步开始时已驻留。相同位置可以沿用原物理地址，前提是页表、映射、输出和 payload 的相关代际也没有变化。仅在已证明可达 DGI 无重复时复用。

这个结论只保证驻留，不保证 TopK 排名不变。要沿用输出，还需逐位置精确比较。相同 Token 的集合不能证明它们位于相同列。

### 5.2 缓存什么

以每行前 P0=1536 列为首个实验段，每请求 4 行共 6144 项。P0 是实验参数。先取得真实连续轨迹，统计 128、256、512、1024、1536 等候选的验证通过率。

- 持有上一成功步这三张结果的有效期凭证。建议在 `vllm_ascend/hisparse/cache_ops.py:45–66,254–290` 的 owner 增加状态行、请求代号、成功提交序号、有效行、组首、形状、stride、source 和 resident 版本、热表和 KV 代际、attention 映射、各输出存储的写入序号及所有权。`first_refs` 属于共享 workspace，不保证下次仍属原状态。指针不变不能替代未被覆盖的证明。
- 保存本段上一步全部位置的**最终 Slot 集合** Bprefix，每请求 320 个 uint32 共 1280 B（1.25 KiB）。上一步刚分配给本段 Miss 的槽也必须加入。旧步普通 hit mask 会漏掉这些槽。不能把整个请求的 hit mask 拿来替代，否则会保护新一步已经不需要的槽。
- 本实验要求上一段和本轮对应段全部为 Cold，旧步 Gather 已完成。本轮逐位置核对新翻译的 Host 与旧 resolved 完全相等。若有 Resident 切换、无效项、页重绑、外部写入、输出被其他事件覆盖或前一轮失败，禁止复用。不要仅用校验和或相似率做正确性判定。

### 5.3 如何修改

落点为 `csrc/attention/hisparse_resolve_residency/op_kernel/hisparse_resolver_kernel.h` 的 B1 特化，沿用 `resolve_vf` 约 282–335 的翻译、399–452 的保护与容量检查、453–529 的分配以及 530 以后的收尾。每次仅对本请求的 4 行做一致判断，其他请求独立决定能否复用。

```text
ok = prior_valid && exact_same_generation && buffers_owned
if ok:
    compare each new cold host in the retained segment with old resolved[p]
    reduce mismatch across the block before overwriting any retained value
if ok and no_mismatch:
    B = private copy of Bprefix
    process only the remaining positions, preserving their original p
    retain the 3 arrays on the matched positions
else:
    execute ordinary B1 with no provisional state published
    if eligible for the next call:
        Bprefix_next = slots actually used by this segment after allocation
always:
    recompute counts, C, swap_counts, errors, first mask and stats as required
    protect all old hits, check capacity, publish the same plan
    commit exact DGI and LRU and only then allow the next version
```

成功时，本段本轮 miss_mask 必须全 0，上一步首 Miss 的 1 不能残留。C 和有效个数仍包括本段。B 与后缀保护做 OR，再 popcount，不能把计数相加。Bprefix 复用成功可直接传递，后缀原子更新只能写 B 的私有副本。全组同步通过后才允许跳过写入。任何失败都应在原位覆盖前退回 B1。不要偷偷复制三张旧数组来维持资格，额外复制会吞掉节省。

**避免负优化。** 固定宽度、无条件整段比较是压力实验。建议正式版先核对首个连续 32 项，出现一个不匹配就放弃整段。命中样本后仍要核对剩余全部位置。失败率高时关闭该模式，只低频采样再评估。每请求成功一次毛省 72 KiB 写入，比较读取 24 KiB，Bprefix 读取 1.25 KiB。全量比较每步都发生且每次另付一次 Bprefix 读或写时，仅按字节粗算，验证通过率须超过 `25.25 / 72 ≈ 35.1%`。新增同步、重新翻译和维护 Bprefix 的计算会进一步提高门槛。先测真实通过率和实际暴露时间。

若没有可靠的代际及缓冲所有权，禁用 R1，明确说明欠缺的证据。不得借用未声明的可写内存保存跨步数据。若现场接口不允许新状态，不要自行修改公开 schema。

## 6. 构建与验收

### 6.1 设备构建和回归

在已配套的 950DT Linux 环境、现场 vLLM-Ascend 分支根目录执行。先保存本地差异与 Base 产物。遵循现场仓库构建方式。以下是参考分支的起点。每个版本换日志目录，重启进程，确认加载新 vendor 路径并重新捕图。

```bash
set -euo pipefail
npu-smi info
git rev-parse HEAD
git status --short
COMPILE_CUSTOM_KERNELS=1 python -m pip install -v --no-build-isolation --no-deps -e . 2>&1 | tee /tmp/hisparse-lookup-build.log
OPS=tests/e2e/nightly/single_node/ops/singlecard_ops
PR=tests/e2e/pull_request/one_card
python -m pytest -q -rs "$OPS/test_hisparse_resolve_residency.py"
python -m pytest -q -rs "$OPS/triton/test_hisparse_gather_compact.py" "$OPS/triton/test_hisparse_invalidate_written_slots.py"
python -m pytest -q -rs "$PR/test_hisparse_integration.py"
python -m pytest -q -rs "$PR/test_hisparse_int8.py" -k resolver_refill_attention
git diff --check
```

在 `test_hisparse_integration.py::test_topk_2048_speculative_union_graph` 保留已有 `(4,10240)` 用例，在此基础上新增多请求及 1024 列 source、resident 的样例。原用例为单请求，Hot 表的 80 个块仅覆盖 Hot 区。给每个请求设置正确的 source 物理页、独立 Hot 区及完整状态，校验 BS=32 时最后一个请求的行偏移、Host 范围与计划尾部。检查 `test_hisparse_resolve_residency.py` 辅助函数的 host_rows，避免较小默认值使测试输入全成无效。设备 Base 和独立参考同时作为真值。遇到旧 DGI 副本时以保护全部副本并取最小 Slot 的实际 kernel 语义为准。

### 6.2 必过的差分和消费者用例

每个版本恢复同一输入、DGI/LRU、Host/Hot payload 与非零哨兵。**逐元素比对 12 项**，即 output、resolved、attention、counts、swap_host、swap_device、swap_counts、miss_mask、errors、stats、DGI、LRU。包括未写计划尾部、非 leader 的错误哨兵、非连续行 stride、mask dtype 和 stats 在已有 int64 基础上的累加。注意原错误路径中哪些字段保留旧值。对原地输出做完整缓冲比较。

|用例|构造和期望|
|---|---|
|最后一个位置保护首槽|source 第 c 列为 c+1，hot_table 同样从 1 开始，resident 全 0，host_rows≥131200，DGI 仅槽 0 为 128，旧 LRU 为自然序。全组 logical 填 1，前 m 个依次填 1..m，最后一个填 0。首个 swap_device=129，末位置 output=128，M=m、J=1|
|窗口边界和跨行|上例 W=512，m=511 和 512 分别对应 A=M、A=M-1。m=2049 时该请求的 swap_counts 为 [2048,1,0,0]。再用 W=2048、m=2047/2048 测真实版本|
|最大键和容量|空 DGI，logical 展平为 [L-N,L)，随机打乱 LRU。M=N，该请求的四行 swap_counts 都为 2048，末 swap_host=131199。key=131071 不得与 EMPTY 混淆|
|副本和错误|DGI 前 2 槽都为 128，logical 全 0 除末位置为 1。回退后保护 2 个槽，旧命中取槽 0。把副本数改为 N，需报 8193，swap_counts 清零，DGI、LRU、stats 和两张 swap 内容不变|
|离散、别名、Resident|多个逻辑列指同一物理页，部分列 Resident 命中，部分引用的 Host 越界。只对合法 Cold 去重。覆盖 source 为 0 或负、token=-1/L、attention_block_stride=192、非恒等 hot_table|
|顺序与并发|把相同 key 放到不同 512 线程轮次及最后一行，反转执行顺序。用奇偶列交错命中/Miss、重复 replay 和同键争用验证顺序与可见性|
|状态与图|C=0、M=0 仍重排、全重复、全不同、满前缀被保护、连续多步、4→3→0→4 有效行、整批末请求部分有效及完全 padding、非零 state、多请求、C8 压紧。强制 source 重排、DGI 失效、state 回收、同址改写、输出缓冲换绑、版本过期、失败后恢复|

每个测试再过三道消费者检查。① Lookup 完成时捕获三张计划和 errors，后续再次确认没有被改写。② 使用真实 compact Gather 和可区分 Host 行号及代际的 payload，验证所有搬运对、未搬运槽及 Attention 读取的实际 KV。③ 下一步从相同旧状态对照重放，逐条比较命中、victim 和完整 LRU。验证之前的输出无法复用时不会读取旧值。禁止跳过测试后标为通过。

### 6.3 必跑性能矩阵

**固定 MTP3、H=10240、TOP-K=2048、L=128K、每请求 4 行。** 每个正式参测版本在同一执行模式下要有以下 28 个独立计时点。表内 B 表示 BS，R 后的两位数字表示目标命中百分数，Hot 容量固定。结果按点给出，不将不同 BS 或命中率混成一个均值。

|BS|整批有效行数|整批引用数|命中 70%|命中 80%|命中 90%|命中 95%|
|---:|---:|---:|---|---|---|---|
|1|4|8,192|B01-R70|B01-R80|B01-R90|B01-R95|
|2|8|16,384|B02-R70|B02-R80|B02-R90|B02-R95|
|4|16|32,768|B04-R70|B04-R80|B04-R90|B04-R95|
|8|32|65,536|B08-R70|B08-R80|B08-R90|B08-R95|
|16|64|131,072|B16-R70|B16-R80|B16-R90|B16-R95|
|24|96|196,608|B24-R70|B24-R80|B24-R90|B24-R95|
|32|128|262,144|B32-R70|B32-R80|B32-R90|B32-R95|

每个版本和执行模式用 `(bs,hit_target_pct)` 验收覆盖范围。分别统计通过、失败、回退、跳过和缺失项，缺卡、内存不足或路径未命中不能标为优化成功。保留完整矩阵及原始时间。若现有基准有特定的 Hit Ratio 定义或固定生成器，保留该口径作为现场对照并写明差异。

### 6.4 命中率定义与可复现造数

**主口径为 Lookup 开始前的 Hot 引用命中率。** 对每个 Cold 位置，读取本步开始前的 DGI 判断是否已缓存。命中率为 `100 × (C-D) / C`，整批按 `100 × (ΣC-ΣD) / ΣC` 加权统计。全 Resident 时 C=0，标为不适用。另报 `100 × (ΣC-ΣM) / ΣC`，与 stats 的增量对应。重复 Miss 会让 D>M，所以不能只用 stats 推断旧 Hot 命中率。

1. **受控矩阵**。每请求 8192 个有效 Cold 位置，Resident 全部无效，旧 DGI 填满 10240 个不同、合法且有匹配 KV 的 Hot 条目，随机化槽顺序及有效 LRU 排列。每个请求在 128K 域内独立选取旧命中和旧未命中 Host。每组内无重复，确保 `C=N=8192`、`J=C-D`、`D=M`，两种命中率口径一致。使用不同于其他请求的随机排列，避免一批请求复制同一组数据。
2. **整数取整**。每请求选 `hit_refs=round(N×hit_target_pct/100)` 个旧 Hot，余下从旧 DGI 之外无放回抽样，拼接并打乱后恢复成 4×2048。用唯一的正 source 页映射回 logical，Host 池大小覆盖所有真实物理页，避免越界变无效。下面的 swap_counts 仅是该主测构造的单请求期望。

|目标 Hit Ratio|每请求旧命中|每请求 D=M|实际 Hit Ratio|每请求期望 swap_counts|
|---:|---:|---:|---:|---|
|70%|5734|2458|69.9951%|[2048, 410, 0, 0]|
|80%|6554|1638|80.0049%|[1638, 0, 0, 0]|
|90%|7373|819|90.0024%|[819, 0, 0, 0]|
|95%|7782|410|94.9951%|[410, 0, 0, 0]|

3. **核验输入和初态**。计时前按初始 DGI 逐请求重新计算真实命中数，要求与表内整数一致，实际百分比与目标相差不超过 0.01 个百分点。校验有效行、每组 D/M 和 swap_counts、整批 stats 增量。为所有版本保存相同的 logical、请求映射、DGI、LRU、Host/Hot 数据、输出初值和种子。每轮预热或计时前在计时区外恢复初态并建立正确的流依赖。不得对已换入同一批 Token 的状态直接重复计时，避免后续变成全命中。
4. **补充真实 MTP3 行间重复与连续状态回放**。保留真实的跨行共享和排名变化，单列 G、D、M、复用率和两种实际命中率。固定初态微基准用于比较 28 个点，不能单靠它判断 R1。连续回放时，各版本从同一初态按各自真实结果递推，正确处理上一轮 Gather，不要在中途清空状态或假设目标命中率自动成立。若每步前 75% 均为未失效的旧 Cold 引用，则下一步命中率至少为 75%，不能强行与 70% 主测合并。
5. **额外回归**。加入同批 Token 随机重排、每步替换四分之一后打乱、全命中、全不同、部分和全 Resident、不同请求间相同逻辑 Token、输出重绑、末位置变化及状态失效。它们不替代主矩阵。

### 6.5 计时与交付

- 用时间线证明**每个 BS 都是整批一次 Lookup kernel，后接原 Gather**。包含表初始化、同步、分流、失败重试、完整状态维护和地址输出。按设备事件计量整批时间，结果单位 µs，记录实际分发路径、核数及每批请求中走优化和回退的组数。eager 与 graph 分列。
- 建议每个点预热 30 次后做 5 批交错配对，每批 100 组。逐点报告完整 Lookup、Lookup+Gather 和现场端到端的 P50、P95、最大值及吞吐。若仅能取得算子时间，明确端到端缺失原因。每秒请求数按 `BS×10^6/整批平均耗时µs` 计算，注明所用边界，不能将 4×BS 行当作请求数。
- 同 BS、同命中率、同模式、同输入比较 R0 与 B1 的增量，也比较每个版本与 B0 的净收益。`时延改善率=100×(1-候选时延/基线时延)`。按 BS 为行、命中率为列分别输出 7×4 的 Lookup P50、P95、Lookup+Gather P50、P95 和相对 B0 的改善率表。额外指出增益最大的点、负优化点、回退比例及 BS 扩大后的变化。
- 交付可回退源码 diff、构建和测试日志、原始 CSV、汇总 CSV、矩阵、至少一条时间线及未通过项。原始 CSV 每行一批，C、D、M、J、G 为整批各请求之和。没有稳定净收益时保留 B0 默认。无需推送远端。

```csv
variant,sha,torch_op,kernel_symbol,case_id,trace,mode,seed,run,sample,bs,mtp,q,rows,topk,hot_slots,context_len,max_union_rows,hit_target_pct,hit_actual_pct,stats_hit_pct,C,D,M,J,G,path,fast_groups,packed_groups,reused_groups,fallback_groups,lookup_kernel_count,lookup_us,lookup_gather_us,e2e_us,correct
```
