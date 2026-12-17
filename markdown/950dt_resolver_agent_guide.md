# HiSparse 950DT SIMT 修改与验收指南

**交付对象**　负责在 Linux + Ascend 950DT 开发机上修改 vLLM-Ascend 的实现 agent。本文可单独交接。下文路径以 vLLM-Ascend 根目录为准，文内相对链接适用于本实验目录。源码基线为 [vllm-project/vllm-ascend @ e70326f9a024fa516c54816ff35e5436537e4145](https://github.com/vllm-project/vllm-ascend/tree/e70326f9a024fa516c54816ff35e5436537e4145/csrc/attention/hisparse_resolve_residency)。

> **给实现 agent 的任务**　先用第 8 节的固定样例跑原版 A5，并保存设备基线。按第 3～6 节分步实现 Ticket、扫描融合和 Paged Bitmap，逐版验证，保留现有通用路径兜底。目标是降低同一请求的六行 TopK 到完整 Attention 索引与 Gather 计划就绪的设备时延，同时保持本步及后续步骤精确等价。第 7～10 节规定构建、差分、回放、性能比较和交付。只把通过正确性并在目标机上证明有收益的路径设为默认。若缺设备，交付代码、可复现命令、已验证范围和待测项，设备时间留空。

## 导航

- [1. 目标与源码事实](#s1) · [2. 行为合同](#s2) · [3. 分派与边界](#s3)
- [4. Ticket 最小改动](#s4) · [5. 共享扫描和 LRU](#s5) · [6. Paged Bitmap 及 UB 地址表](#s6)
- [7. 构建和加载](#s7) · [8. 带期望结果的可运行用例](#s8) · [9. NPU 回归矩阵](#s9) · [10. 性能与交付](#s10)

<a id="s1"></a>

## 1. 先确认真正执行的代码

### 1.1 固定形状和比较基线

| 参数 | 目标 | 实现含义 |
|---|---:|---|
| 请求数、Q、K | 1、6、2048 | `logical[6,2048]`，所有有效行的 `requests` 相同，组内位置 `p=(row-first)*K+i` |
| N、H | 12288、14336 | N 为原始引用数，H 为每个 state 的 Hot Slot 数，Hot 表至少 112 列 |
| L、块长 | 131072、128 | 目标源表 1024 列。`L` 没有作为标量传入算子，实际列数可因预分配而更大 |
| `union_rows`、S | 12288、16384 | 前者为容量合同，后者为本例实际临时 Hash 桶数。以 tiling 输出为准 |
| 线程 | 512 / block | 16 个 32-lane warp，N、H、S 分别需 24、28、32 批。引用 tile 数 384，LRU tile 数 448 |
| 主测输出 | 非 compact、带 counts 和 attention、带三项 swap、`miss_mask=None` | 同测生产实际组合。C8 带容量的压紧路径及 attention 为空的路径均需回归 |

**当前主路径只有一个 block 做完整请求。** Host 按总行数发射 6 个 block，`requests` 相同的后五行在 K269 返回。`H=14336` 走 `resolve_vf<false>`。入口 E183 的 `true` 分支在 K179 把 H 固定为 10240，且附带全 Resident 证明。只放宽 E183 条件会让尾部 4096 个 Slot 消失。arch22 的协作分支仅服务 A2/A3。

**实施顺序**

| 版本 | 唯一需要回答的问题 | 交付依据 |
|---|---|---|
| A0 | 原版是否命中目标 shape，单步和连续步分别多慢 | 记录输入几何、二进制、分派、算子时间、全字段输出 |
| T1 | 记住首次桶号是否抵消 16 位 UB 读写成本 | 保留原计数、Hash 全表 Miss 扫描和 LRU 流程，替换三处重复查询 |
| T2 | 去掉全表统计、第二次 GM 读 LRU、逐行归约是否划算 | 分别量测联合扫描、合并 counts、小表预取，提取可供 P 复用的后半段 |
| P | 离散页下，页目录与位图开销是否小于剩余 Token 探测 | 复用 T2 的保护、分配、回写逻辑，以紧凑编号替换桶号 |
| P 的单项消融 | Guard、预取、压紧支持各自是否值得 | 同一输入同一初态比较。简单路径更快时按实测选择 |

前次 CPU SIMT 主样本为 seed 45、60 步合成 MTP5，平均每步 6987.67 个唯一 Cold 行、6477.83 个保护槽、509.83 个唯一 Miss。A0 / 组合 Ticket / Paged 平均 warp 探测轮数约 **6266 / 3704 / 443**，主要 GM 数组逻辑流量约 **822 / 368 / 318 KiB**。12 步离散页样本探测轮数约 **5637 / 2845 / 905**。Ticket 的流量数据包含多项融合，不能归给 T1。Paged 的额外成本包括 4096 个位图字的清零与前缀、原子竞争、对引用与 DGI 的 rank 计算和同步。设备时间须单独测量。[CPU 模拟报告](simt_950dt_cpu.md) · [原始汇总](../results/simt_warp_summary.csv) · [生成负载](../benchmarks/run_simt.py)

### 1.2 源码地图

`OP=csrc/attention/hisparse_resolve_residency`。下文 K、E、S、T 为下表文件的行号前缀，均指上述 SHA。若目标分支已更新，按函数和语句重新定位并记录差异。

| 文件及定位 | 当前行为 | 建议动作 |
|---|---|---|
| [K · op_kernel/hisparse_resolver_kernel.h](../upstream/vllm-ascend/csrc/attention/hisparse_resolve_residency/op_kernel/hisparse_resolver_kernel.h) 13–97、102–153、155–568 | `prefix`、`hash_slot`、`store_miss`、`lookup`、`compact_attention`、`resolve_vf` | **主改动**。在确定组范围后选择特化 helper。复用原有 primitive、错误和收尾逻辑 |
| [E · op_kernel/hisparse_resolve_residency.cpp](../upstream/vllm-ascend/csrc/attention/hisparse_resolve_residency/op_kernel/hisparse_resolve_residency.cpp) 98–189 | A5 描述符、`TPipe::InitBuffer`、`asc_vf_call` | 首版可沿用 false VF。需隔离寄存器压力时另设独立入口。保持 4–96 的 arch22 路径 |
| [S · op_kernel/resolver_scratch.h](../upstream/vllm-ascend/csrc/attention/hisparse_resolve_residency/op_kernel/resolver_scratch.h) 7–38 | 描述符、DCache、`resolver_scratch_bytes` 与 Hash 容量 | 添加命名布局常量、对齐与边界断言。优先在原分配内复用 |
| [T · op_host/hisparse_resolve_residency_tiling.cpp](../upstream/vllm-ascend/csrc/attention/hisparse_resolve_residency/op_host/hisparse_resolve_residency_tiling.cpp) 72–124、197–235、263、313–322 | `TileResolve` 校验、查询平台 UB、设置 local memory、A5 按 rows 分派 | 原分配够用时沿用。若改变预算或增加内部标志，见第 3 节 |
| [op_host/hisparse_resolve_residency_tiling.h](../upstream/vllm-ascend/csrc/attention/hisparse_resolve_residency/op_host/hisparse_resolve_residency_tiling.h) 14–44、[CMakeLists.txt](../upstream/vllm-ascend/csrc/attention/hisparse_resolve_residency/op_host/CMakeLists.txt) 12–15 | 序列化字段，`--cce-auto-sync=off` | 所有跨线程读写显式同步。内部 tiling 变化须联编两端 |
| [Torch 注册](../upstream/vllm-ascend/csrc/torch_binding.cpp) 2932–2942、[Adapter](../upstream/vllm-ascend/csrc/attention/hisparse_resolve_residency/hisparse_resolve_residency_torch_adpt.h) 23–46、57–127 | `validate_resolver_scratch`、27 个参数、`EXEC_NPU_CMD`、A5 内核累加 stats | 核对 ABI。Torch schema、Meta、ACLNN 接口及调用顺序保持兼容 |
| [cache_ops.py](../upstream/vllm-ascend/vllm_ascend/hisparse/cache_ops.py) 46–63、135–290、292–374 | `ResolverWorkspace`、`HiSparseNPUOps._resolve`、Gather、Invalidate | `resolved` 绑定 `workspace.first_refs`。生产 wrapper 传空 mask、null block 0。直接 Torch 调用支持其他值 |
| [backend.py](../upstream/vllm-ascend/vllm_ascend/hisparse/backend.py) 38–47、144–192、[sfa_hisparse.py](../upstream/vllm-ascend/vllm_ascend/attention/sfa_hisparse.py) 753–789 | 工作区复用、C8 的 capacity/stride、`cache.swap_in` 或 `cache.resolve_residency`、`_attention_physical` | 在实际环境核对外部 vLLM Core 的调用。用真实输入检查覆盖率，尤其是 compact 和表宽 |
| [Triton 消费端](../upstream/vllm-ascend/vllm_ascend/ops/triton/hisparse.py) 110–184、186 起 | `gather_rows_kernel` 按 counts 读计划，按虚拟页计算 payload 地址；写入失效 | 用实际搬运结果验证地址单位和跨步一致性 |
| [单算子测试](../upstream/vllm-ascend/tests/e2e/nightly/single_node/ops/singlecard_ops/test_hisparse_resolve_residency.py) 32–228、230–421 | `_a5_only`、`resolver`、`reference`、`run_resolver` | 补固定 shape、页别名、重复副本、错误及回放 |
| [集成测试](../upstream/vllm-ascend/tests/e2e/pull_request/one_card/test_hisparse_integration.py) 20–37、171–335、338–449、453 起 | 950 环境、stride/padding、图回放、真实 Gather | 增加 (6,14336) 覆盖及 1024 列实际分页样本 |

### 1.3 开工前保留的证据

在目标仓库根目录执行。另存 A0 构建日志、可加载软件包、输入快照和输出，使用独立工作目录或构建环境避免覆盖。

```bash
git rev-parse HEAD
git status --short
git grep -n -E 'resolve_vf|resolver_hash_capacity|resolver_scratch_bytes|SetLocalMemorySize' -- csrc/attention/hisparse_resolve_residency
git grep -n 'hisparse_resolve_residency' -- csrc/torch_binding.cpp vllm_ascend/hisparse tests/e2e
```

在一次调试运行中从 wrapper 记录 shape、dtype、stride、非空指针组合、块长、`host_rows`、`union_rows`、`attention_capacity`。在计时区外核对 `requests/states/valid_rows` 与源表宽度。外部 Core 版本可能改变调用参数。若真实流量走 compact 或表宽大于 1024，先把相应分支列入验证和覆盖率，避免用仅命中合成输入的结果上线。

<a id="s2"></a>

## 2. 每个版本都要满足的行为合同

K158–182 将 E137–181 的指针和标量恢复到 VF。`d[0..7]` 依次为 logical、requests、states、source、resident、hot_table、dgi、lru，`d[8..18]` 为 output、attention、resolved、counts、swap_host、swap_device、swap_counts、miss_mask、stats、errors、valid_rows。`d[32..38]` 为 rows、topk、hot、hostRows、logicalStride、stateIndexCount、tagRows。`d[39..47]` 为两套页表的行数、列数、行步长、块长及 residentNullBlock。`d[48..56]` 为 hotBlockSize、hotTableStride、attentionStride、attentionBlockStride、countsStride、maxUnionRows、hashSize、attentionCapacity、byteMissMask。**描述符顺序与 Torch 入参顺序不同**，保持 E 中映射。

### 2.1 成功路径

1. **连续请求分组**。K182–200、269–271 将有效行数截断到 [0,rows]。`first` 是 leader 的全局行号，`end` 为开区间上界。`requests` 为空时每行独立。`source`、`hot_table` 以 request 取行，`resident`、`dgi`、`lru` 以 state 取行。多个组使用独立 state。`p` 为组内编号，输出索引 `g=int64_t(first)*K+p`。逻辑输入用 `int64_t(row)*d[36]+i`，其他带步长字段按各自 stride 取址。
2. **地址翻译**。K282–310 先检查 state、token 和页边界。源页必须正，Host 行限定在 `[0,d[35])`。Resident 页须非负且不等于 null block；有合法 Resident 时即使 Host 行无效也可输出 Device 行。`resolved[g]` 总是填真实 Host 行或 -1，包括 Resident 引用。`device<0 && host>=0` 才为 Cold。缺 source 等通用规则交回原逻辑。页乘法和 GM 偏移先扩到 64 位再检查，再按合同收窄。
3. **保护**。先将 6 行全部 Cold 按真实 Host 行去重。扫描同一 state 的 H 个 DGI，所有命中副本都受保护，映射取最小 Slot ID。只有 Resident 的引用不参与 Cold 集合。C 是 Cold 引用数，J 是受保护的 **Slot 数**，M 是唯一未命中 Host 行数。存在副本时 J 可能大于命中的唯一 Host 行数。
4. **计划顺序**。First Miss 按最早组内 `p` 排序。按旧 LRU 从前到后得到未保护序列 F 和受保护序列 P。第 r 个 Miss 选 `F[r]`，完整新 LRU 为 `F[M:] + F[:M] + P`。不要优先空槽、按桶号或 Compact ID 排序，也不要逐 Query 提前分配。M=0 且 C>0 仍可能重排 LRU。
5. **地址单位**。`dgi[state,slot]=host`。`physical=hot_table[request,slot/128]*128+slot%128`。计划写 `swap_host[first*K+r]=host` 和 `swap_device[first*K+r]=physical`。`swap_counts[row]=clamp(M-(row-first)*K,0,K)`。未使用的计划尾部保留旧值。`store_miss(d,g,1)` 只写首次 Miss 的原位置，其他位置 0。计划紧排位置通常与 mask 位置不同。
6. **两个消费者**。`output[g]` 为原位置物理行。`attention[row*d[50]+i]` 为按 `d[51]` 换算的行。只有 `d[55]>0` 时按容量过滤、稳定压紧、尾补 -1 并更新 counts。`compact_attention` 会复用整块 scratch，须等 Ticket、Values、LRU 的最后一次读取完成。`counts` 非 compact 时统计每行 `device>=0 || host>=0`，包含重复引用。`stats` 为累加的 int64 两项 `[C-M,M]`，沿用 K564–567 的原子加。
7. **依赖顺序**。本算子分配并写回 DGI、LRU 和计划，同步交给已有 Gather。KV 在 Gather 完成后才可消费。同一状态下一步和 follower 仍遵守已有 stream/event 顺序。每次调用重读可变表和状态，图回放时禁止沿用上一次的页目录、Ticket、位图或容量判断。

### 2.2 必须逐字段比较的旁路和错误

| 条件 | K 行号 | 预期 |
|---|---|---|
| padding 行 | 183–197 | errors 整行 0，output/resolved/attention 为 -1，mask、counts、swap_counts 为 0，计划尾部原样 |
| 同组有效非 leader | 269 | 本 block 退出，leader 负责全组输出。有效非 leader 的 errors 行保持调用前内容 |
| 无效 state 或 C=0 | 320–335 | swap_counts 清零，保留翻译和 Attention 结果。DGI、LRU、stats 无增量。注意通用空 state 与全 Resident 的差异 |
| 原 Token Hash 插入失败 | 365–384 | leader errors 首项 -1，保留翻译出的 Resident 结果和原错误处理。目标 S>N，这条路径主要靠通用回归覆盖 |
| `J+M>d[53]` 或 `M>H-J` | 435–452 | leader errors 首项写 J+M，其他 7 项 0。全组 output、attention 为 -1，resolved 保留，swap_counts 与 mask 清零。compact counts 为 0，非 compact counts 保留翻译计数。DGI、LRU、stats、两张计划内容均与调用前相同 |
| 成功 | 278–280、478–567 | 只清 leader 的 errors 行。正确写入上述状态及所有已绑定输出。每一条 raw Torch 可选输出独立守卫，三项 swap 成组存在 |

**提交点**放在 J、M 已经算完且容量检查通过之后。之前可写与 A0 一致的翻译结果、零 mask、counts 和 leader errors。DGI、LRU、计划、非零 mask、stats 全部在成功后写入。专用路径不能中途修改状态再跳回 A0。完整参数见 [接口合同](interface_contract.md)。

<a id="s3"></a>

## 3. 分派、兜底与资源边界

### 3.1 在 K271 后分派

优先给 `resolve_vf` 增加一个组级、全 block 一致的条件。保留 K183–268 的 padding、旧 10240 特化和 K269 的非 leader 处理。下文为结构伪码，函数名可按项目调整。实现用相邻代码已有的 `__simt_callee__ inline`、`__ubuf__`、`__gm__` 和 `asc_syncthreads()`，VF 通过已有 `asc_vf_call` 调用。

```cpp
// after computing end, before the original scratch pointer split
const bool target = !kQualified && end - first == 6 &&
    topk == 2048 && hot == 14336 && hash_size == 16384 &&
    int(d[53]) == 12288 && int(d[48]) == 128 &&
    requests && state_valid && request >= 0 &&
    source && request < int(d[39]) && int(d[42]) == 128 &&
    resident && state < int(d[43]) && int(d[46]) == 128 &&
    table && dgi && lru && resolved && output;
const bool exact_tables = int(d[40]) == 1024 && int(d[44]) == 1024;
if (target && !compact) {
    // Use the selected, compiled-in candidate. All threads take the same branch.
    // P requires exact_tables for this first implementation.
    // T1 can still handle wider tables using existing translation.
    // Return only after the selected path has completed the whole group.
}
// Existing generic path follows.
```

- 首次验证可只启用 `first==0 && rows==6 && valid_rows==6`，随后去掉此额外限制并通过多组测试。`rows==6` 单独无法证明六行属于同一请求。`valid_rows`、请求和 state 由设备动态决定，tiling 只看静态几何。若第 9 节尚未通过 compact 回归，`compact` 沿用 A0。
- T1 仅用原翻译逻辑，可去掉无关的表宽限制。P 第一版要求两表恰好 1024 列。若真实表更宽，不能只加载前 1024 列后把其他合法引用当无效。先走 T，再评估对本组 token 最大页号做**写前统一验证**的成本，只有所有有效引用都在窗口内才启用窗口版；页别名在覆盖范围内重新归一。
- 预取 Hot 表 112 项前需要保证真实表宽。Python wrapper 见 cache_ops.py 215–224。原描述符只有行 stride，单靠 stride 不能证明有效列数。可先对 Hot 保留按需读取。若要给直接调用也做完整预取，在 T 从 `GetInputShape(kHotTableInput)` 验证二维形状、request 行与列数，传入内部行列几何并在设备再校验 request，或对缺少证明的调用禁用该项预取。
- 用独立提交或仅开发期的编译常量做 A0/T1/T2/P 消融，避免新增生产环境变量、Tensor 参数或每步 Host 判定。最终保留可读的特化分派，避免多个相同的 400 行 VF 副本。建议实现一个共享后半段，T 用桶号，P 用 Compact ID。
- 先测 false VF 内部分派对普通 shape 的寄存器和代码体积影响。若编译报告或延迟显示退化，可在 E183 前根据静态几何选择独立 VF，内部仍执行同一套动态组检查和兜底。把共用逻辑抽为 callee，避免 VF 内再启动 VF。
- 验证确实走新分支。建议在**一次性诊断构建**中让 tid 0 在特化成功出口将 leader `errors[first*8+7]` 写为路径编号，在诊断专用 raw 测试核对目标与 fallback，再删除标记、重编并重跑全字段测试。此构建仅用于辨别分派，不能拿来跑生产、正常正确性或性能验收。能从设备调试器直接观察分支时优先用调试器。

### 3.2 原始分配能否容纳 Ticket

S21–38 的原始计算在本形状为

```text
tiles = ceil(14336 / 32) = 448
words = align_up(2*16384 + 14336 + 2*448 + 64, 16) = 48064
ubBytes = 512 + 48064*4 = 192768 B = 188.25 KiB
```

以 **descriptor 起点为字节 0**，E135–136 传给 VF 的 `scratch` 已经跳过 512 B。所有下表按左闭右开，按表内绝对偏移寻址时使用 `scratch 字节指针 + (offset - 512)`。保留地址空间修饰。禁止将字节数直接加到 int32 指针上。

| A0 字节区间 [起点,终点) | 用途 |
|---|---|
| [0,512) | descriptor，直到最后都有效 |
| [512,66048) | keys，16384 × int32 |
| [66048,131584) | values，16384 × int32 |
| [131584,188928) | temp，14336 × int32 |
| [188928,190720) / [190720,192512) | masks / offsets，各 448 × 4 B |
| [192512,192768) | sums，64 × int32，含 `kTotal` 和 `kError` |

直接追加 24 KiB Ticket 会到 212.25 KiB。**优先把旧 temp 改成 16 位排列区并复用其剩余空间**。第 4、6 节均给出原 192768 B 内的候选布局，无需为这两个版本扩大申请。CPU 报告的 206.94 KiB 是另一套保守布局，不能充当实际指针安全证明。

在 S 中用具名常量推导 offset、结束位置、末端对齐和数组个数，对目标形状 `static_assert`。若 constexpr 在设备编译上下文不可直接用，沿用 S57–61 的 host/device 写法，并在 Host 侧断言。额外验证 16 位 UB 独立读写能生成目标支持的指令，尤其相邻半字由不同 lane 写的排列。若出现 32 位读改写或编译器不支持，改为有单一写者的成对打包或使用足额的独立布局重新测，禁止依赖两个线程写同一字侥幸成功。

**如确需扩容**，S 定义独立的 fast bytes，T197–219 在原 `hashSize` 算完后比较 `max(baseBytes,fastBytes) <= ubBudget`，不满足就只申请 base 并禁用快路径。T204 的 `SetLocalMemorySize`、T219 的 `set_ubBytes`、E134 的 `InitBuffer` 和设备端布局必须一致。可在 tiling.h 末尾新增内部字段，所有分支初始化，E 传入未占用的描述符项并核对布局。Adapter 仅收到 hot、union 两个值，原最低预算校验继续保证 fallback 可用。不要因为可选快路径超限拒绝原来合法的 shape。记录实际 `GetCoreMemSize` 返回值及 S10、16–19 的 DCache 预算，避免把 CPU 的 216 KiB 或静态 224 KiB 当实机常量。

<a id="s4"></a>

## 4. T1 最小改动，保存桶号

### 4.1 先拆 temp，再替换三次查询

在目标组中用 `uint16_t ticket[12288]` 占 [131584,156160)，`int16_t order[14336]` 占 [156160,184832)。[184832,188928) 剩 4096 B。前段 `order[slot]` 暂存保护标记 0/1，等 K409 全部 LRU mask 建好才允许覆盖成排列。`keys`、`values`、`masks`、`offsets` 和 `sums` 地址照旧。K392、402、432、486、528 全部使用同一份 16 位区并以 int 做下标运算。16 位只存 Slot、桶号和标志，保留 `values` 为有符号 int32。

| 位置 | 当前动作 | T1 修改 |
|---|---|---|
| K272–280 | 计算 UB 指针 | 绑定上述视图；只在 `N<=12288` 且 S 匹配时使用 |
| K344–368 | 对每个 Cold 引用插入或匹配 Hash | 每个 p 先写 `0xffff`，在 插入新键或匹配已有键的成功分支中保存最终 h。第一次插入者和后续重复引用都必须写 |
| K385–395 | DGI 按 Host ID 查询并保护 | 继续调用原 `lookup`，每个 Slot 写 0 或 1，保留 K393 的有符号 `asc_atomic_min` 取最小副本。DGI 没有引用 Ticket |
| K435–452 | 扫 S 统计并检查容量 | T1 保留，T2 才去掉 |
| K455–468 | **第一次重复查询**，标记首次 Miss | `h=ticket[p]`，先排除哨兵，再判 `values[h]==p`。这里省掉重新读取 output、resolved 和探测 |
| K478–495 | **第二次重复查询**，为首次 Miss 分配 | `h=ticket[p]`，T1 可直接 `host=keys[h]`。沿用原 rank、Slot 和写计划顺序 |
| K497–523 | 迭代分支也有查表 | 本例 `12288 <= min(448,512)*32`，固定进入前一分支。通用迭代路径保留原实现，勿让更大组误用 Ticket |
| K535–545 | **第三次重复查询**，最终输出 | 有 Ticket 时直接读 `values[h] & kSlotMask`，按 Hot 表映射；无 Ticket 时沿用翻译阶段 device 或 -1 |
| K554–567 | compact 与 stats | 按第 2 节处理。将 Ticket 地址保留到最后一个消费者完成 |

```cpp
// K344–368, schematic. One thread owns each p.
const int p = (row - first) * topk + i;
ticket[p] = kNoTicket;  // uint16_t(0xffff)
if (output[g] < 0 && host >= 0) {
    int h = hash_slot(host, hash_size);
    for (int probe = 0; probe < hash_size; ++probe) {
        int old = keys[h];
        if (old == -1) old = asc_atomic_cas(keys + h, -1, host);
        if (old == -1 || old == host) {
            if (values[h] > p) asc_atomic_min(values + h, p);
            ticket[p] = static_cast<uint16_t>(h);
            break;
        }
        h = h + 1 == hash_size ? 0 : h + 1;
    }
    if (ticket[p] == kNoTicket) asc_atomic_or(sums + kError, 1);
}
// Publish after all rows. Keep the existing error path before DGI.
```

```cpp
// K457–468: every lane participates in ballot, including inactive lanes.
const int id = active ? int(ticket[p]) : int(kNoTicket);
const bool first_miss = id != kNoTicket && values[id] == p;
const uint32_t mask = asc_ballot(int(first_miss));
```

**证明**。K352–363 中 key 仅从 -1 变为不可搬移的 Host 行。CAS 失败必须检查返回的真实旧值，其他线程插入同一个 key 也算成功。桶号确定后，`values[h]` 从最早 p 变为带符号位的命中 Slot，或在分配时变为 `kMiss | slot`。取票只依赖 key 的稳定性。原来有 C 次首次检查、M 次计划分配、C 次输出查表可省，合计 **2C+M**，主样本平均约 25086 次逻辑查询。每次可能有多轮 probe。一次 DGI 扫描和第一次建表仍在。

**T1 验收**。在同一输入对比 A0 全字段。诊断构建可在 DGI 前验证每张有效票 `ticket[p]<S && keys[ticket[p]]==resolved[g]`；验证 Resident 和无效引用均为哨兵，slot 0、最后一个桶 16383 都可正常编码。验证 31/32、511/512、2047/2048 及 12287 的跨批重复。若 T1 变慢，单独分析 16 位 UB 写与探测收益，仍可用 T1 作为 T2 的语义基线。

<a id="s5"></a>

## 5. T2 将两套扫描合并，保持原 LRU 精确次序

### 5.1 去掉独立 Miss 统计和第二次 LRU 读取

K399–434 当前先产生 Hit mask、scan 和分区，两遍读 GM 的 int16 LRU。K435–440 扫 16384 桶统计 M。K453–477 再复用同一套 masks 统计首次 Miss。目标是让两组 mask 共存，分配前同时得到 J 与 M。**K387 已经只扫描一次 DGI**，继续从这一次扫描记录保护标记。

T2 在 K395 所有线程结束 DGI 查询后，原 `keys` 可退役。将 [512,29184) 用作原 LRU 快照 `int16_t snapshot[H]`，[29184,30720) 和 [30720,32256) 用作 `uint32_t missMasks[384]`、`int32_t missOffsets[384]`。原 K275–277 的表改作 `hitMasks[448]`、`hitOffsets[448]`、sums。`values` 和 Ticket 始终活跃。**T2 分配时从 `resolved[g]` 取 M 个 Host 行**，此时 `keys[h]` 已被覆盖。后续 P 分配时改从 UB stage 取。

1. 线程按旧 LRU 位置 `x=base+tid` 连续读取一次 `slot=lru[state*H+x]` 并写 snapshot。按 Slot 查保护标记，`asc_ballot` 产生按旧 LRU **位置** 编号的 hitMasks。Slot 编号与旧 LRU 位置不是同一坐标。
2. 线程按原始引用位置 p 读 Ticket 和 Values，生成 `ticket[p]!=0xffff && values[ticket[p]]==p` 的 missMasks。每个 warp 只由 lane 0 写 mask，非活动 lane 以 false 参加。全部完成后同步。此时旧保护标记才可被 order 覆盖。
3. 可先连续执行两次已有 `prefix`，中间保存总数并显式同步。通过后做单次打包 scan。两个数组都不超过 512 项，分别把第 t 个 tile 的 Hit 数放低 16 位、Miss 数放高 16 位，同一线程持有两个计数。K27 的 prefix 返回 inclusive。低位总和最多 14336，不会向高位进位，高位最多 12288，打包结果小于 INT32_MAX，故中间累加也安全。通用 shape 不能无条件套用。
4. 一次读取总数，完成容量检查。通过后按原 K426–434 写出稳定分区。分配和回写继续使用 K486、524–529 的原布局，避免同时翻转两套数组。
5. 所有首次 Miss 线程写完 Values 才能开始最终输出。分配以后重复引用的 `values[id]` 可能已变为 `kMiss | slot`，首次标记必须取自冻结的 missMasks。

```cpp
// All 512 lanes have completed mask production before this point.
asc_syncthreads();
const int h = tid < 448 ? __popc(hitMasks[tid]) : 0;
const int m = tid < 384 ? __popc(missMasks[tid]) : 0;
const int packed = h + (m << 16);
const int exclusive = prefix(packed, sums, tid) - packed;
const int totals = sums[kTotal];
if (tid < 448) hitOffsets[tid] = exclusive & 0xffff;
if (tid < 384) missOffsets[tid] = exclusive >> 16;
const int J = totals & 0xffff;
const int M = totals >> 16;
asc_syncthreads();
// Uniform failure branch here, before any persistent mutation.
```

令 `before(mask,offset,x) = offset[x>>5] + popcount(mask[x>>5] & ((1u<<(x&31))-1u))`。注意 bit 31 使用无符号常量。稳定分区采用下列等价公式。

```text
对旧位置 x，a = 此前命中数 = before(hitMasks,hitOffsets,x)
  若 hit    order[a]               = snapshot[x]
  若未命中 order[H - 1 - (x - a)] = snapshot[x]
同步，order 现在是 P + reverse(F)
对 missMasks 的每个置位 p
  r = before(missMasks,missOffsets,p)
  slot = order[H - 1 - r]
  id = ticket[p]
  host = T2 用 resolved[first*K+p]，P 用 stage[p]
  values[id] = kMiss | slot
  写 dgi、计划、原位置 mask，沿用 K490–494
同步，所有 slot 结果已对输出阶段可见
沿用 K524–529 按连续目标地址写回 F[M:] + F[:M] + P
```

**容易漏掉的例子**。旧 LRU 为 `[4,2,0,5,1,3]`，保护 Slot 2 和 3，M=2。此时 `P=[2,3]`，`F=[4,0,5,1]`，order 为 `[2,3,1,5,0,4]`。首两个 Miss 依次拿 4、0，最终 LRU 必须为 `[5,1,4,0,2,3]`。检查整个排列与未保护槽顺序。

### 5.2 合并 counts，再独立试预取

- **计数**。K311–319 非 compact 且有 counts 时，每行调用 prefix 并在复用 sums 前同步，再归约 C。固定 K=2048 时每个线程每行处理 4 个位置，所有 lane 完整参与。每个 warp 用 K30–33 的 shuffle 加法归约，lane 31 写 `rowPartial[6][16]`，每线程再累计六行 Cold 数，warp 归约到 `coldPartial[16]`。一次 block 同步后由 7 个 warp 各归约 16 个数，其余 lane 补零，指定 lane 写 6 个 counts 和共享 C，再同步后统一判断 C。无 counts 或 compact 时只需 C。T2 可放 [184832,185216)、[185216,185280)，C 单独放 [185280,185344) 控制区。`sums[kTotal]` 会被下一次 prefix 覆盖。
- **预取**。以 512 线程分两批各读 1024 个 source、resident 表项到 order 的前 8192 B，保留独立 stride。Hot 表 112 项需要 448 B，可用 [185344,185792)，前提见第 3 节。读完后同步。等翻译、计数及所有表读取结束后才可将 order 用于保护标记。先分开测 source/resident 和 Hot 表，避免多余预取拖慢全 Resident。
- **减少 GM 回读**。基于 T1 再做单独消融。翻译时给 Cold 位置写临时 `0xfffe`，其他位置写 `0xffff`，保留 resolved。仅非 Cold 直接输出 device 和映射后的 attention。统一确认 C 后，Cold 位置只需读一次 resolved 建表，用真实桶覆盖 `0xfffe`。最终仅为 Cold 写 output 和 attention。目标 S>N，专用路径中若保留建表失败分支，要补齐所有 Cold 的 -1 与原错误结果。所有提交前禁止让 `0xfffe` 索引 values。首版维持原有完整翻译写回也可，分别记录流量。扩展 compact 时需处理整行压紧和全部无效项。
- **保留 Resident 快速退出**。预先清 16384 桶或先建页目录会让 C=0 白付成本。先把 C 算完，再决定是否初始化 Hash。仅在真实 trace 的全 Resident 占比与耗时支持时再比较无条件融合建表。
- **T2 单独验收**。调试版对 384、448 项 offsets 做 CPU exclusive scan 对照，J 按副本计，M 按第一个引用计。比较 M=0、1、2047、2048、2049、12288、容量失败与随机 LRU。不能用减少同步数字代替正确性。

<a id="s6"></a>

## 6. Paged Bitmap 实现规格

P 调整 K282–335 的翻译与计数，替换 K336–395 的 Token Hash 构建与 DGI 查询，其后使用第 5 节同一套流程。页目录只在当前请求、本次调用、本 AIV 内存活。DGI 始终存真实 Host 行，原有回收、失效和 Gather 继续生效。

### 6.1 先解决两个编码问题

**第一个是物理页别名。** 逻辑页 0、1 若均映射到物理页 5001，则逻辑 Token 1 与 129 对应同一个 Host 行 640129。以源表正物理页作 key，同时对每个 bucket 的 logical page 做 atomic min，得到 canonical page 0。两次引用都应定位到位图第 1 位。Resident 判断始终按原始逻辑页独立执行；仅 Cold 参与归一。

**第二个是 17 位下标。** 位图覆盖 `0..131071`，16 位 Ticket 装不下原始 Token 或位图下标。先用 int32 的 stage 保存翻译结果及 Cold 的原 token，使用 `-(token+2)` 表示 Cold，-1 表示无效，非负表示 Resident device。只对检查过 `0<=token<L` 的 Cold 编码。生成 rank 后再把 stage 的 Cold 项改成真实 Host 行，同时填 16 位 Ticket。此后由 Ticket 哨兵区分 stage 的含义。位图中至多 N 个 1，所以有效 Compact ID 至多 12287，字前缀至多 12288。

### 6.2 可放进现有申请的候选 UB 布局

以下沿用第 3 节的 descriptor 绝对字节坐标，起点均为 64 B 的倍数。布局与前面 T1/T2 互斥。原 `sums` 地址在 P 中迁到 [512,768)，使用 helper 时显式传新指针。预留区按实际用途定义，不能再叠加同生命周期数组。

| 区间 | 类型与长度 | 活跃阶段及含义 |
|---|---|---|
| [0,512) | descriptor | 全程 |
| [512,768) | int32[64] | prefix、kTotal、kError |
| [768,1152) / [1152,1216) | int32[96] / int32[16] | 行统计和 Cold 归约 |
| [1216,1280) | int32[16] | 单独存 C、U、错误等控制字。每次调用初始化 |
| [1280,1728) | int32[112] | 可选 Hot 表缓存 |
| [1728,26304) | uint16[12288] | 每个引用最终的 Compact ID 或 0xffff |
| [26304,75456) | int32[12288] | stage，负编码转换后供计划和结果使用 |
| [75456,124608) | int32[12288] | values，保存命中或最早位置，分配后保存 Slot |

**从 [124608,192768) 开始为复用区，分三个生命周期。**

| 翻译、建页目录、生成 rank 期间 | 用途 |
|---|---|
| [124608,128704) / [128704,132800) | src、res 各 int32[1024]，只读当前 request/state 的列 |
| [132800,134848) | pageBucket，uint16[1024]，逻辑页到页桶，非法页 0xffff |
| [134848,151232) / [151232,167616) | pageKeys、canonical 各 int32[4096]，前者空桶 -1，后者初值 INT_MAX |
| [167616,184000) | 位图 4096 个 32 位字，读位用 uint32，原子 OR 按工具链签名使用 32 位操作 |
| [184000,192192) | wordBase，uint16[4096]，每字之前的置位总数 |

**DGI 期间**，在全部引用完成 rank 和 stage 转换后同步。src、res、pageBucket 退役。将 [124608,126400) 用作 `slotBits[448]`，每 32 个 Slot 由一次 ballot 写一个保护字。继续保留 pageKeys、canonical、位图和 wordBase 到 DGI 最后一次读取。结束并同步后才允许进入第三种布局。

| 保护发布后的地址 | 类型与作用 |
|---|---|
| [124608,126400) | 保留 slotBits，按 Slot 编号查询，直到 LRU masks 完成 |
| [126400,127936) | 可选 uint32[384]，按 Compact ID 排列的冻结 Hit 标记，用于 Guard |
| [127936,156608) / [156608,185280) | int16[14336] × 2，snapshot 和 order |
| [185280,187072) / [187072,188864) | 448 个 hitMasks、448 个 hitOffsets，每项 4 B |
| [188864,190400) / [190400,191936) | 384 个 missMasks、384 个 missOffsets，每项 4 B |

最高结束位置 `max(192192,191936)=192192`，离现有申请末尾还有 576 B。这是**数组手工布局**，要求编译确认指针偏移、对齐、访问宽度、尾部向量指令及临时存储。也可按实际预算独立扩大布局，按第 3 节同步改 tiling。局部数组意外分配、寄存器溢出和性能均需实测。

### 6.3 按数据依赖写代码

**P0　翻译与计数。** 按真实行 stride 预取表并同步。沿用 K282–315 的边界、Resident 和 Host 规则。写 resolved、零 mask、`stage[p]`、初始无票标记和统计，按第 5 节合并归约。若 C=0，直接用 stage 输出非 Cold 结果和 Attention，清 swap_counts，保持错误行语义。若调用原 K320 的旁路，先确保原来它从 GM 读取的 output 已填好。首版可保留 A0 的 provisional output，后续再消除。

**P1　建目录。** 512 线程并行初始化 4096 桶和位图，初始化 `values[0:N]` 为 INT_MAX，清控制字后同步。每个 lane 处理两个逻辑页。源页 `src[col]<=0` 则写无票并跳过。其他页 CAS 插入或匹配，碰撞向后探测、4096 环回，以 4096 次为绝对上限。成功后保存 `pageBucket[col]=h` 并 `asc_atomic_min(canonical+h,col)`。等所有页写完后同步，才读取 canonical。最多 1024 个不同正页，4096 桶足够。异常需要全组一致退出到安全路径，禁止用哨兵访问数组。

**页 Hash 的起始桶要特别注意。** [CPU home_buckets](../cpu/simt.py) 166–168 针对 4096 桶取乘积高 12 位。K68–72 的通用 `hash_slot` 对 2 的幂取低位，直接复用会改变离散页的冲突分布。页插入和页查询须使用相同函数。Token Hash 仍保留 K68 的算法。

```cpp
__simt_callee__ inline int page_home(int page) {
    const uint32_t mixed = uint32_t(page) * 2654435761U;
    return int(mixed >> 20);
}
```

**P2　建 Cold 集合。** 对 `stage[p]<=-2` 解码 token，取 `col=token>>7`，`off=token&127`。`rel=(canonical[pageBucket[col]]<<7)+off`。用 `asc_atomic_or` 对 `bits[rel>>5]` 写 `1u<<(rel&31)`。先实现每个 Cold 一次原子 OR 的正确版本。相同 bit 重复 OR 幂等，同字不同 bit 也需要原子更新。同步后位图冻结。若编译器只支持有符号 int 原子，按位传递掩码；位测试、右移和 `bit-1` 全部用无符号。

**P3　4096 字前缀。** 每个线程负责连续 8 字 `[8*tid,8*tid+8)`。先求这 8 字的 popcount 之和，再一次 block prefix，最后写本线程 8 个 exclusive 前缀。可第二次从 UB 读取 8 个字，避免每线程长期保留 8 个寄存器。若改成 `tid+512*i`，直接按 tid 做一次 prefix 会打乱顺序。U 为所有置位总数，必须 ≤N。

```cpp
const int begin = 8 * tid;
int count = 0;
for (int j = 0; j < 8; ++j) count += __popc(bits[begin + j]);
int base = prefix(count, sums, tid) - count;
if (tid == 0) control[kUnique] = sums[kTotal];
for (int j = 0; j < 8; ++j) {
    wordBase[begin + j] = static_cast<uint16_t>(base);
    base += __popc(bits[begin + j]);
}
asc_syncthreads();
```

**P4　生成引用 Ticket。** 使用同一个 rank 函数服务引用和 DGI。不存在的 bit 必须返回 -1，否则一个未请求 Token 会误指向下一个已请求 Token。Cold 的 id 必须落在 `[0,U)`。写入 `ticket[p]` 后，用 src 和 token 偏移恢复真实 Host 行到 stage，也可从 `resolved[g]` 读取作为首版。其他项保留无票和原 stage。全组同步后才覆盖 src。

```cpp
// rel has been checked to be in [0, 131072).
const int w = rel >> 5;
const uint32_t bit = 1u << (rel & 31);
const uint32_t word = uint32_t(bits[w]);
if ((word & bit) == 0) return -1;
return int(wordBase[w]) + __popc(word & (bit - 1u));
```

**P5　扫描 DGI 并保护副本。** 28 批，每线程读一个 Slot 的 Host tag。负 tag 先排除，再以 `page=tag>>7` 查 pageKeys，空桶或未找到视为未保护。匹配则用 `canonical[h]*128+(tag&127)` 求 rank。若 id 有效，执行 `asc_atomic_min(values+id, kHit | slot)`。每个 Slot 独立参加 ballot，lane 0 写 `slotBits[slot>>5]`。**不能只保护 atomic min 的胜者**。所有 lane 完成 DGI 读取、保护和 min 后同步，才可复用目录存储。保持既有有符号 kHit 编码，避免把 CPU 模拟中的 `H+position` 混入 K463 的 `values[id]==p` 判断。

**P6　找最早 Miss。** 最简单版本对每个有票引用 `asc_atomic_min(values+id,p)`，负的 Hit 值一定更小。完成后同步。Guard 消融可以在 P5 结束后先给每个 id 生成只读的 `hitById` 位图，条件 `values[id]<0`，中间同步，再仅让未命中的 id 竞争最小 p。这可避免在同一阶段混用普通 load 和并发原子写。用 word ballot 构建时所有 lane 参与，未用的 id 置 0。该变体比 CPU 中的乐观判重多一遍扫描，按实测决定是否采用。原子 OR 或 min 的额外跳过优化必须有目标编译器下的并发语义依据。完整重复、Zipf 和低位碰撞是必测输入。

**P7　复用 T2 的后半段。** hitMasks 输入由 `slotBits[slot>>5]` 对应位判断；missMasks 仍为 `values[ticket[p]]==p`。按第 5 节做联合 prefix、先验容量检查、稳定 LRU、计划回写和输出。此时 `stage[p]` 对有票项保存真实 Host 行，`values[ticket[p]] & kSlotMask` 生成 Slot。对无票项直接取 stage 中的 device 或 -1。输出结束后如需调用 `compact_attention`，按 K554–562 先完成所有读者及一致性判断，再让整块 scratch 被复用。

### 6.4 同步审查清单

| 生产者 → 消费者 | 最容易出现的故障 |
|---|---|
| 初始化 → CAS / min / OR；页插入 → canonical 读取 | 旧桶、页别名偶发拆成两个 id |
| 位图 OR → popcount → wordBase → rank | 取到半成品前缀，跨 31/32 位或第 4095 字出错 |
| 引用 stage 转换 → 覆盖 src；DGI 查页 → 复用页目录 | 部分线程取到 LRU 或 slotBits 当页号 |
| 保护 min → 首次位置 min → missMasks | 把命中误报成 Miss，重复计划 |
| 两组 mask → prefix → offsets → 分区 → 取 victim | 乱序，覆盖受保护槽或部分提交 |
| 分配写 Values → 读输出；所有读者 → compact | 部分重复引用拿到原 position 或临时压紧数据 |

沿用 K27–49 中 prefix 自带的两次同步；它返回后仍有线程在读共享 sums。覆盖前先让所有线程取到总数和 per-warp 前缀。所有 `asc_syncthreads` 必须由整个 block 一致到达。不要在某个 lane 的 invalid、miss 或 probe 循环中放 block barrier。CPU 模拟的 12/19 次同步是估算，不能用它作为删除必要屏障的依据。

<a id="s7"></a>

## 7. 在 950DT 开发机上构建和确认加载

### 7.1 建立可复现的 A0

在已按该 commit 准备好 CANN、驱动、匹配版 vLLM Core、torch、torch-npu、Triton、编译依赖和测试依赖的 **Linux 950DT** 环境执行。以下为仓库构建入口，命令从根目录运行。先确认 `npu-smi info` 的实际型号，`SOC_VERSION` 由 setup.py 自动探测，若环境已有该变量则核对是当前芯片对应的 `ascend950...` 值。给定的安装命令假定依赖已就绪。首次安装参照[本版本安装文档](../upstream/vllm-ascend/docs/source/getting_started/installation/install_vllm_ascend.inc.md)。

```bash
set -euo pipefail
npu-smi info
git rev-parse HEAD
git submodule status
python -m pip show torch torch-npu vllm vllm-ascend
COMPILE_CUSTOM_KERNELS=1 python -m pip install -v --no-build-isolation --no-deps -e . 2>&1 | tee /tmp/hisparse-A0-build.log
rg 'ascend950|hisparse_resolve_residency|HisparseResolveResidency|installer finished' /tmp/hisparse-A0-build.log
```

- [setup.py](../upstream/vllm-ascend/setup.py) 141–164、399–405 构建 ACLNN 和扩展。[csrc/build_aclnn.sh](../upstream/vllm-ascend/csrc/build_aclnn.sh) 190–229 包含目标算子，267–299 生成并安装到 `vllm_ascend/_cann_ops_custom`。脚本会清理当前 checkout 的构建输出和已安装自定义算子目录。使用实验专用 checkout，保留可还原 A0 包及哈希。
- 每版修改后换日志名并重编。已有可编辑安装且只改 CANN 代码时，可按 setup.py 199 的调用用 `bash csrc/build_aclnn.sh "$PWD" "$SOC_VERSION"` 重建，前提是 shell 中已显式设置正确的非空 SOC_VERSION。修改共享头、Adapter、tiling 或 Python 扩展时按完整命令重建。每版重新启动 Python 进程，重新捕获图。
- 记录设备和 CANN 版本、编译选项、产物路径、构建时间和摘要。若命中旧编译缓存，使用隔离的构建目录/干净 checkout 复核。核对 [utils.py](../upstream/vllm-ascend/vllm_ascend/utils.py) 662–671 的 `bootstrap_custom_op_env` 指向本次 vendor 目录。`hasattr(torch.ops...)` 只能证明 schema 存在，仍需实际运行样例及路径命中验证。
- 收集编译报告中的 UB/local memory、寄存器使用、spill、指令体积，和 A0 对照。第 8 节会调用 `hisparse_resolver_validate_scratch(14336,12288)`，它只检查基线最低要求。还需确认本次 tiling 的 `hashSize=16384`、`ubBytes=192768` 或实际新预算和正确分支。
- 无卡时可在本实验目录运行 `python -m unittest tests.test_simt -v`。这验证 CPU 模型。A5 上的编译、回放、Gather 和性能需单独记录。

<a id="s8"></a>

## 8. 固定形状的独立差分样例

### 8.1 为什么不能只调用原 reference

单算子测试 `reference()` 69–133 对正常无副本样本适用。第 113 行字典推导按 LRU 遍历，相同 Host 的最后一个副本覆盖先前值。K393 使用有符号 atomic min，选最小 Slot。该 reference 也没有完整模拟 host_rows、源页 0、有效前缀、原位 errors、所有 mask 和容量失败。`run_resolver()` 151–220 默认 `host_rows=64`，将 valid_rows 和 mask 设为 None，返回的八项没有 resolved 和 errors。已有 A5 测试不能代替目标样例；第 547、1064、1137 行附近的若干图和溢出测试受 `_arch22_only` 限制。

下例以 **独立手写期望数组** 覆盖这些差异，使用真实 Torch 入参顺序。把下方完整 Python 代码保存为 `/tmp/check_hisparse_950.py`，在 A0、T1、T2、P 各自加载环境中执行 `python /tmp/check_hisparse_950.py`，期望每版 16 个 PASS。无须分配示例物理页号对应的巨大 Host KV 池，raw Resolve 只用容量和整数表。真实 Gather 用第 9 节的小范围物理页方案。

- 首次引用 p=0 的 logical=131071 对应最后一位，Host 行 2560511；p=1、2 为页别名，同为 640129；p=31、32 同为 640130。它们最终只产生三次换入，顺序与位图顺序不同。
- p=12287 才引用已缓存的 Host 行 1280129。Slot 0、127、14335 全部保护，选 Slot 0。前三个未保护槽为 1、2、3，故 `swap_device[:3]=[129,130,131]`，最后一个输出为 128。共 C=9、M=3，stats 增量 [6,3]，首项跨过 32 位边界。
- p=4 的 source 页为 0，Resident 仍有效。compact 上限只允许 Resident 页 210 的首行，过滤 211 并压紧。overflow 版本有 J=12289、M=3，leader 报 12292，所有状态和计划尾部保留。
- 该样例故意使用非零 errors、计划哨兵和初始 stats。常规性能测量另用真实密度分布。

```python
import numpy as np

Q, K, H, L, B = 6, 2048, 14336, 131072, 128  # B 在这段代码里表示块长
N = Q * K
FIELDS = ("dgi", "lru", "output", "resolved", "errors", "attention",
          "counts", "swap_host", "swap_device", "swap_counts", "miss_mask", "stats")


def make_case(compact=False, overflow=False, mask_type=np.uint8):
    def rows(fill=-9, dtype=np.int32):
        return np.full((Q, K), fill, dtype=dtype)

    logical = rows(-1)
    logical.flat[[0, 1, 2, 3, 4, 5, 31, 32, 511, 512, K, N - 1]] = [
        L - 1, 1, 129, 512, 384, L, 130, 2, 1, 129, L - 1, 257
    ]
    source = np.arange(1, 1025, dtype=np.int32)[None, :]
    source[0, :4] = [5001, 5001, 10001, 0]
    source[0, -1] = 20003
    resident = np.zeros_like(source)
    resident[0, 3:5] = [211, 210]
    dgi = np.full((1, H), -1, np.int32)
    dgi[0, [0, 127, H - 1]] = 10001 * B + 1
    if overflow:
        dgi[0, :N] = 10001 * B + 1  # J=N+1，M=3
    a = dict(
        logical=logical, hot_table=np.arange(1, 113, dtype=np.int32)[None, :],
        requests=np.zeros(Q, np.int32), states=np.zeros(1, np.int32),
        source=source, resident=resident, valid_rows=np.array([Q], np.int32),
        dgi=dgi, lru=np.arange(H, dtype=np.int16)[None, :],
        output=rows(), resolved=rows(), errors=np.full((Q, 8), 23, np.int32),
        attention=rows(), counts=np.full(Q, -9, np.int32),
        swap_host=rows(), swap_device=rows(), swap_counts=np.full(Q, -9, np.int32),
        miss_mask=None if mask_type is None else rows(1, mask_type),
        stats=np.array([2**32 - 1, 17], np.int64),
        host_rows=20004 * B, hot_block_size=B, source_block_size=B, resident_block_size=B,
        resident_null_block=0, attention_block_stride=192, union_rows=N,
        attention_capacity=210 * 192 + 1 if compact else 0,
    )
    expected = {k: a[k].copy() for k in FIELDS if a[k] is not None}
    expected["output"].fill(-1)
    expected["resolved"].fill(-1)
    expected["resolved"].flat[[0, K]] = 20003 * B + 127
    expected["resolved"].flat[[1, 2, 511, 512]] = 5001 * B + 1
    expected["resolved"].flat[[31, 32]] = 5001 * B + 2
    expected["resolved"].flat[3] = 5 * B
    expected["resolved"].flat[N - 1] = 10001 * B + 1
    expected["errors"][0] = 0
    expected["swap_counts"].fill(0)
    expected["counts"][:] = [9, 1, 0, 0, 0, 1]
    if mask_type is not None:
        expected["miss_mask"].fill(0)
    if overflow:
        expected["errors"][0, 0] = N + 4
    else:
        hosts = [20003 * B + 127, 5001 * B + 1, 5001 * B + 2]
        expected["swap_host"][0, :3] = hosts
        expected["swap_device"][0, :3] = [129, 130, 131]
        expected["swap_counts"][0] = 3
        expected["dgi"][0, 1:4] = hosts
        expected["lru"][0] = np.r_[4:127, 128:H-1, 1, 2, 3, 0, 127, H-1]
        expected["stats"] += [6, 3]
        if mask_type is not None:
            expected["miss_mask"].flat[[0, 1, 31]] = 1
        expected["output"].flat[[0, 1, 2, 3, 4, 31, 32, 511, 512, K, N - 1]] = [
            129, 130, 130, 210 * B, 211 * B, 131, 131, 130, 130, 129, 128
        ]
    expected["attention"].fill(-1)
    for r, out in enumerate(expected["output"]):
        mapped = np.where(out >= 0, out // B * 192 + out % B, -1)
        if compact:
            mapped = mapped[(mapped >= 0) & (mapped < a["attention_capacity"])]
            expected["counts"][r] = len(mapped)
        expected["attention"][r, :len(mapped)] = mapped
    return a, expected


def run_device():
    import os
    import torch
    import torch_npu
    from vllm_ascend.utils import bootstrap_custom_op_env

    bootstrap_custom_op_env()
    import vllm_ascend.vllm_ascend_C as extension

    assert torch.npu.is_available()
    torch.npu.set_device(0)
    print(torch.npu.get_device_name(0), torch.__version__, torch_npu.__version__)
    print(extension.__file__, os.environ.get("ASCEND_CUSTOM_OPP_PATH"))
    assert torch.npu.get_device_name(0).startswith("Ascend950")
    torch.ops._C_ascend.hisparse_resolver_validate_scratch(H, N)
    op = torch.ops._C_ascend.hisparse_resolve_residency
    inputs = ("logical", "hot_table", "requests", "states", "source", "resident", "valid_rows")
    attrs = ("host_rows", "hot_block_size", "source_block_size", "resident_block_size",
             "resident_null_block", "attention_block_stride", "union_rows", "attention_capacity")
    for compact in (False, True):
        for overflow in (False, True):
            for dtype in (None, np.int32, np.uint8, np.bool_):
                a, expected = make_case(compact, overflow, dtype)
                tensors = {
                    k: None if a[k] is None else torch.from_numpy(a[k].copy(order="C")).npu()
                    for k in inputs + FIELDS
                }
                args = [tensors[k] for k in inputs + FIELDS] + [a[k] for k in attrs]
                result = op(*args)
                torch.npu.synchronize()
                assert result is None
                for k, want in expected.items():
                    got = tensors[k].cpu()
                    torch.testing.assert_close(got, torch.from_numpy(want), rtol=0, atol=0,
                                               msg=f"{compact=} {overflow=} {dtype=} {k=}")
                print("PASS", compact, overflow, dtype)


if __name__ == "__main__":
    run_device()
```

### 8.2 如何将样例并入上游

在 `tests/e2e/nightly/single_node/ops/singlecard_ops/test_hisparse_resolve_residency.py` 复用 `@_a5_only` 和 `resolver` fixture，将 `make_case` 作为本地数据生成 helper，引入表驱动的参数组合。适配成项目已有 Torch 风格也可。避免改写原 reference 使另一架构的行为被一起改变。失败时保留具体字段、首个差异的 row/col、expected/actual、Host 行、原始 DGI 副本和旧 LRU 排名。为调试可在测试端构造 CPU 反查，生产接口无需额外输出。

<a id="s9"></a>

## 9. 验证矩阵与执行顺序

### 9.1 先跑原有测试，再覆盖新分支

以下每一行都在上游根目录执行。用 `-rs` 查看跳过原因，A5 路径若因缺失扩展、设备型号或 torch-npu 而全部 skip，记为未验证。新增测试函数名建议包含 `mtp5_950`，便于聚焦回归。

```bash
NIGHTLY=tests/e2e/nightly/single_node/ops/singlecard_ops
PR=tests/e2e/pull_request/one_card
python -m pytest -q -rs "$NIGHTLY/test_hisparse_resolve_residency.py"
python -m pytest -q -rs "$PR/test_hisparse_integration.py" -k 'native_resolver or resolver_strides or speculative_union or random_request_unions'
python -m pytest -q -rs "$NIGHTLY/triton/test_hisparse_gather_compact.py" "$NIGHTLY/triton/test_hisparse_gather_plan.py" "$NIGHTLY/triton/test_hisparse_invalidate_written_slots.py"
python -m pytest -q -rs "$PR/test_hisparse_int8.py" -k 'resolver_refill_attention'
python -m pytest -q -rs "$PR/test_hisparse_attention.py"
python -m pytest -q -rs "$PR/test_hisparse_integration.py"
git diff --check
```

在进入上游 PR 流程时按 [AGENTS.md](../upstream/vllm-ascend/AGENTS.md) 运行 `bash format.sh ci`，检查格式变更。优先扩充现有文件的参数表。若新增 PR 测试文件，按该仓库规则登记运行时间和 A5 路由。共享 tiling 或公共头有行为变化时在 A2/A3 的编译和测试环境也跑对应回归，分别列出设备结果。

### 9.2 关键测试数据与断言

下表的目标 shape 都要有一次可辨别分派的运行。凡属于 fallback 的组合，也要确认 A0 和候选的可见字段相等。所有输入预先保存；对每个版本深拷贝原始可变张量。避免用上一个版本修改过的 DGI 和 LRU 当下一个版本的输入。

| 场景 | 构造 | 判定 |
|---|---|---|
| 全部不同且全 Miss | logical=0..12287，source=1..1024，Hot 表=1..112，空 DGI，LRU=0..14335，host_rows=131200 | 输出与两张有效计划均为 logical+128，每行 swap_counts=2048，stats 增量 [0,12288]，LRU 为 [12288..14335,0..12287] |
| 原样第二次执行 | 接上一步，保留 DGI/LRU、已回填 Hot 和累加 stats | M=0，stats 总计 [12288,12288]，本步不写计划尾部。换乱序 LRU 再做全 Hit，核对稳定分区 |
| 单一 Host，全重复 | 全部为同一合法 Cold，DGI 空 | 仅首位置 mask=1，M=1，stats 增量 [12287,1]，所有输出同址。再跑已命中版本 |
| 计划跨行 | 构造 M=1、2047、2048、2049、4097，剩余为重复 | M=2049 时 swap_counts=[2048,1,0,0,0,0]。首位置散布各行，计划仍从 first 连续写 |
| 边界与碰撞 | 位置及 token 覆盖 0、31、32、127、128、511、512、2047、2048、65535、65536、131071、-1、131072，位置只取合法范围；Token Hash 碰撞用 `(p%1536)+16384*(p//1536)` | 不因 16 位截断合并不同 Token，验证尾字 bit31、相邻位、同桶冲突、首次顺序和环回。构造 page_home 相同的不同正物理页，查找仍比较完整 page key |
| 离散页和别名 | 1024 个离散正页；再让两列相同，含同偏移和不同偏移、其中一列 Resident、0/负源页、非零 null block | 同 Host Cold 合并，不同偏移分开；原逻辑页 Resident 独立。DGI 包含目录外页、同页未置位行和 -1，均不误保护 |
| 晚到 Hit 与副本 | 仅最后一个引用需要旧 LRU 前部 Slot，多个副本横跨 32、128、512 和最后一个 Slot，乱序 LRU | 保护全部副本，取最小 slot。J 按全部副本计；校验所有 LRU 元素及排列唯一性 |
| 容量等号和越界 | 单一命中 Host 重复放入 DGI，另留一个唯一 Miss，分别令 J=N-1、N、H | 首例 J+M=N 成功，后两例失败且无部分提交。较小 union_rows 另测通用 Hash 满与容量失败 |
| Resident、空行 | 0%、50%、100% Resident，另测全无效、Host 达到 host_rows 上界、Resident 有效而 Host 无效 | C=0 跳过维护。核对 resolved、counts、mask 和输出。容量非零时区分映射后有效数 |
| 不同 request/state | 12 行分两组，每组 6 行，requests=[1×6,0×6]，states=[1,0]，两表行内容不同。再改成 3+3、6+1、单行 | request/state 不可互换，`first!=0` 时 ticket 仍从 0 编，GM 计划起点含 first。不同 state 不串写 |
| padding 与可选项 | `valid_rows` 取 -1、0、1、5、6、大于 rows、None；无 requests、无 states、无 source、无 resident、无 attention、无 counts、无 stats、三张 swap 同时 None，mask 取 None/bool/uint8/int32 | 逐项走支持的组合，验证有效非 leader errors 哨兵和 padding 清零，避免对空指针预取。compact 需要 attention |
| 行步长和邻接污染 | logical、source、resident、hot_table、attention 从加宽底表切片，末维 stride=1；counts 用跨步列，attention_block_stride=192。基底空隙填哨兵 | 比较视图及整个底表的未写区域。先在 NPU 上分配底表并切片，避免迁移时变回连续。output、resolved 和计划沿用合同的连续形式 |
| 压紧和边界地址 | capacity=0、仅容纳部分映射行、恰好等于某个 mapped 值、全有效，绑原始输出和带间隙 attention | `mapped==capacity` 无效，稳定顺序、尾补 -1、counts 正确。output 和 swap_device 仍是虚拟行 |
| 通用形状回归 | H=10240 的旧特化、4096 的迭代路径，K 非 32/512 倍数，源表 112/1023/1025/2048 列，不同块长、较小 union_rows、非 2 的幂实际 S | 维持原合法范围、故障码和旁路。确认没有读到固定长度数组外面 |

**独立 oracle 的最低要求**。如无法访问本实验目录，可在测试端据第 2 节实现以下 CPU 参考，保持纯逻辑，禁止以新内核输出生成期望。对容易误判的副本和非法页另用第 8 节手写向量。

```text
逐组翻译并保存 cold_refs = [(p,host), ...]，按 p 递增
unique = 按插入顺序去重的 host 列表
wanted = set(unique)
P = [s for s in old_lru if old_dgi[s] in wanted]
F = [s for s in old_lru if old_dgi[s] not in wanted]
对 P 逐项取 mapping[host] = 该 host 的最小 slot
misses = [host for host in unique if host 不在 mapping]
先验证 len(P) + len(misses) 和 len(F)，失败按第 2.2 节处理并退出本组
逐个配对 misses 与 F 前段，写 mapping、dgi、计划及第一处 mask
逐位置生成 output、attention、counts，更新 LRU 和 stats
```

### 9.3 图回放、跨流和下游消费

1. 在 `test_hisparse_integration.py:338` 的参数表中加入 `(6,14336)`，保留 `cross_stream=False/True`。原函数用同一个 112 列 table 作为 source 和 hot_table，**这个改动主要验证 T 与 fallback**。P 的验证还需要单独准备 1024 列 source 和 resident。
2. 复制该函数的绑定方式到公用 helper。真实 Gather 用受控物理池，例如正页 1..1024 的随机置换，或 1..1152 内选 1024 个离散页，`host_rows=(max_page+1)*128`、width=576、BF16。Hot 表仍为 1..112，Hot 池至少 113 页。将原 `expected=logical+block` 改为独立 oracle，换入源与目标通常不同。真实输入只选 Cold 时可先不绑定 Resident payload。为页别名或重复 Hit 构造场景时，预填每个已有 Slot 对应的真实 payload。
3. 让每个 Host 行可辨认。例如前四个 BF16 元素分别填 Host 行号的四个字节，其他元素填随列变化的已知值。用 `ops.hisparse_gather_compact(host,hot,sh,sd,sc)` 真搬运。对每个 Cold 引用比较 `hot[physical//128,physical%128]` 和 `host[resolved]`，同时核对未选 Slot、Hot 间隙、旧计划尾部未被错误消费。勿用第 8 节的高页号为每个样本实际分配巨量 KV。
4. 对 C8 入口参考 [test_hisparse_int8.py](../upstream/vllm-ascend/tests/e2e/pull_request/one_card/test_hisparse_int8.py) 的 `test_int8_resolver_refill_attention`，验证非紧密 stride、容量裁剪及 Attention 实际消费。只跑随机 Attention 单测无法证明本次生成的计划正确。
5. 参照集成测试 397–448，先 warmup，捕获后重新初始化 DGI/LRU/stats 和输入，再 replay。保持张量地址不变，用 `copy_` 修改内容。轮换 `valid_rows=6→5→0→6`、全 Resident→混合→Cold、源页别名→不同页、合法→容量不足→合法。换源数据时同步完成规定的 tags 失效。确认 P 与 fallback 同一张图中均能正确执行。
6. 做两类序列。一类每步恢复相同初态，至少重复 100 次排查偶发并发错误。另一类真实串行延续 DGI、LRU、KV 和 stats，跑 60 步 MTP5，包含写失效、回收和同址重用。重用 Host 行前调用已有失效流程，验证新 payload 被重新换入。若是专门测试 Resolve 的元数据基准，可独立回放快照，结果标明未测 Gather。
7. 跨流遵循生产依赖，生产者通知 Resolve，Resolve 通知 Gather，Gather 完成后才读 payload。对照默认流与独立拷贝流。预热、捕获、重放时都保留 workspace、输入、Host 映射和 graph 的所有者，先 reset graph 再释放映射。
8. 每步比较 12 个字段以及未写尾部。额外验证每个 state 的 LRU 是 0..H-1 的排列，`sum(swap_counts)=M`，非空 mask 的置位数等于 M，所有有效计划 Host 唯一、Victim 互异且与保护集合不相交。错误路径单独核对事务性。若运行环境具备设备侧越界和竞态检查工具，把首尾越界、半字并发写和 barrier 分歧列为重点。

<a id="s10"></a>

## 10. 性能实验、默认选择与交付

### 10.1 同一工作负载，隔离不同成本

| 测量 | 计时边界 | 用途 |
|---|---|---|
| Resolve 单算子 | 已就绪输入到原位输出和状态可见 | 主判据。分别测 eager 的设备时间和图回放，记录 kernel duration 与 event 包围时间 |
| Resolve + Gather | 同一流上从 Resolve 前到实际 KV 搬运结束，或用跨流 event 建依赖 | 排查计划顺序或写回导致的下游退化 |
| Decode 消费路径 | TopK 就绪到 Attention 消费结束，若有模型环境再测逐 token 延迟 | 排查额外算子、Host 同步、流等待、图重捕获。注明外部模型与版本 |

建议在上游 `benchmarks/` 增加独立的开发基准，复用 [prepare_indexer_indices.py](../upstream/vllm-ascend/benchmarks/prepare_indexer_indices.py) 31–63 的 NPU Event 和 graph 形式。**这里的算子会修改输入状态**，不能直接照搬其无状态重复循环。

- 从实验目录 `benchmarks/run_simt.py:19–53,101–134` 的 `frames(name,seed=45)` 取 `mtp5` 60 步、`scatter` 12 步、`churn`、`same`、`zipf`、`resident50`、`resident100`、`skew`、`alias`。每个 trace 的 DGI、LRU 从首帧初始化并向后传递，保存每一步**执行前**的输入快照和 A0 期望。`alias` 在这里是低位碰撞，物理页别名另用第 8 节。`scatter` 来自很大的虚拟物理页范围，仅对 raw op 使用这些编号。
- 若另一台机器只有上游仓库，先将快照用 NumPy 数组导出为分步 NPZ 或以固定种子独立构造并记录生成方法。对 A0 和每个候选共享同一套数据。实际请求还要抽样表宽、受保护比例、命中率、可选项和 compact 比例。记录目标形状中走 P、T、A0 的组数。
- 建议每形状先热身 30 次，然后至少 5 批，每批不少于 100 个有效计时样本。交错执行 A0 和候选批次，检查频率、其他任务和异常波动。逐步样本报告 P50、P95、最大值；批量图平均值另列。用单步 event 计算分位数时，报告测量分辨率和空 event 开销。短到无法分辨时，用 timeline 的设备 kernel duration 与批量结果交叉验证。
- 原始调用计时前预分配所有张量、events 和快照，恢复 DGI/LRU 及输出初态，复制输入和同步在计时区外。计时区内只放目标调用。避免 `.item()`、`.cpu()`、日志、随机生成和 Python oracle。图模式可在一次 capture 内展开多个**独立绑定**的状态快照，在 replay 前恢复全部初态，或重放真实连续 trace 并逐轮复位。相同张量连续执行几百次通常会退化为首步 Miss、其余全 Hit。
- 同时记录 C、U、J、M 和 stats 增量。M 不同就先定位正确性或输入差异。按 trace 分层，冷启动单列，不能把稀疏全重复样本与真实 MTP5 混成一个均值。每个样本留存版本、step、seed、工作负载和路径。
- 在同一台 950DT 上另开 profiling 运行，记录实际内核名称、次数、device duration、stream wait、核使用、GM 读写量、寄存器与 spill。按工具实际可用指标补充 UB 访问冲突、原子和同步开销；缺失项标为未采集。单独计数构建可统计探测、Guard 命中等，正式计时移除。CPU probe 轮数不能直接换算设备时间。
- 新方案的收益按 `(A0_us - candidate_us)/A0_us` 报告，另列 P 相对 T2 的边际收益。对本机 A0 重复测量估计噪声范围。若目标负载收益落在噪声内，或 P95、典型回退形状、完整消费路径出现稳定退化，保留较简实现，写清受影响分布。不要预设硬件加速倍数。

单步设备时间宏观示例，所有操作都在同一流上，本段用于说明边界。用已有的 op 与预分配参数实际执行。跨流版本要在结束 event 前等待最后一个消费者。

```python
start = torch.npu.Event(enable_timing=True)
end = torch.npu.Event(enable_timing=True)
# Restore this step's inputs and state on the same stream before start.
start.record()
op(*args)
end.record()
end.synchronize()
elapsed_us = start.elapsed_time(end) * 1000
```

### 10.2 失败时优先排查

| 现象 | 首查代码 |
|---|---|
| 耗时完全没变化 | 是否仍加载旧 vendor、`d[53]` 是否等于 12288、实际表宽、compact、valid_rows 与请求分组是否命中专用分支 |
| 只有末尾 4096 个 Slot 错 | E183/K179 是否错误复用了 10240 的 true 分支 |
| 只有离散页或别名出错 | page_home 两端是否一致、canonical 发布、pageBucket 哨兵、原 Resident 页是否误被归一 |
| 只在 65536 以上出错 | 是否用 uint16 保存了 17 位 rel 或将物理 Host 行当成相对下标 |
| 输出值集合相同但计划或 LRU 顺序不同 | 最早 p、打包前缀、保护副本、旧 LRU 坐标、plan 起点、反向 F 取槽 |
| 第二步才错 | 是否只比较 output、过早覆盖 keys、DGI 写成 Compact ID、LRU 分区错误、Gather 尚未完成或失效序列不一致 |
| 只在 compact / graph 时错 | `d[50..55]`、原输出与压紧输出混淆、scratch 最后读者、动态 valid_rows、上一轮残留字与捕获期缓存 |
| 偶发不一致或卡死 | barrier 非一致、sums 过早重用、跨 warp 同字半写、升序与乱序重复 CAS、普通 load 与原子并发、缺少流依赖 |
| P 的探测少但时延差 | 4096 字前缀、DGI 页查询、OR 热点、Guard 额外遍历、寄存器溢出、表预取对全 Resident 的固定开销 |

### 10.3 完成交付的判断

1. 附上基线 SHA、改动文件、每版差异与编译方式、设备环境和分派覆盖证据。明确默认路径、适用 shape、兜底触发条件及如何恢复 A0。
2. 附上原版和候选的全字段差分、目标 shape 16 项样例、图回放、跨流、真实 Gather、错误保态、旧 shape 和 A2/A3 涉及范围。分列通过、失败、跳过、未执行以及原因。每个修复保留能复现故障的最小测试。
3. 给出按版本与 trace 的原始计时 CSV、P50/P95/最大值、C/U/J/M、速比、实际 UB、spill 和下游指标。建议列名 `variant,trace,step,seed,mode,path,C,U,J,M,resolve_us,resolve_gather_us,attention_end_us,ub_bytes,correct`。附 profiler 证据。避免在正式补丁保留 debug 标记或改变接口的统计输出。
4. **决策顺序**。正确性全通过后先比较 A0 与 T2，再比较 T2 与 P。若 P 只在某类表宽和负载占优，优先使用廉价且可证明的几何条件选择。若真实窗口始终可证明连续，可另测 Local 省去页目录。L=128K 自身不能证明 Host 物理连续。
5. **后续并行实验的启动条件**。当单请求优化后 profile 仍显示单 block 限制时，另做 3 核与 4 核对照。先确定每组工作区、跨核可见性、全局首次位置、全副本保护和统一容量校验，再谈分区写回。T263 的合作分支限定 arch22，A5 的 T320、E125 目前为逐行 block 和零用户 workspace。不能通过直接启用 arch22 key 或移除 K269 的 return 来并行。上一轮多核代理只测有界窗口位图。它给出的 4 核 1.51× 依赖假设带宽与同步成本，不能作为 P 的验收指标。
6. **范围控制**。保持一次 Resolve、精确 LRU、已有 Gather 和图依赖。永久 Logical ID、异步 LRU、改变淘汰策略、接口裁剪会引入独立的生命周期或语义问题，放到后续独立评审。优先交付可单独复核和回退的正确优化。

### 10.4 本指南已做的核对

本次只生成交接建议。核对了上面列出的本地源码和构建入口，运行了 CPU SIMT 六项测试。第 8 节的 NumPy 期望向量在 16 种组合下与实验室 A0 一致；其中非 compact 的 8 种另与 Ticket、Paged 模拟对照。另用一个 192768 B 的 NumPy 缓冲按第 6 节偏移复用内存，核对 110 个合成步骤及 2 个非 compact 定向样例的结果，覆盖 8 字前缀、打包扫描和稳定分区。此核对为顺序数组模拟。AscendC 编译、950DT 上的指令、并发可见性、图回放、真实 KV 搬运及设备耗时均待实现 agent 在目标机验证。
