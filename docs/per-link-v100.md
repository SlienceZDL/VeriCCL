# VeriCCL 逐链路校准、多通道合成与 V100 验证

针对下文逐链路模型在两轮调度上的低估，见[分轮校准、逐个 XML 的误差和两机复测](v100-rounds/README.md)。该实验使用相同的逐链路模型和候选集，另测一轮、三轮的参考工作量。

本分支从 `vericcl-v5` 的 `4028d7060351d738f2b6e64eee5b806a0df67d61` 分出。沿用 topology、sketch、atom、runtime 四份输入，最终仍由 `best/accepted.json` 指向通过检查的 XML 和 sidecar。以下功能通过可选配置启用，仓库中的示例输入和已有 XML 均未改写。

目标是在相同算子、规模、数据类型、原地语义、消息量、GPU 映射、HCA、协议和 buffer 下，让合格候选的 in-place algbw 尽可能高。对固定消息量，这等价于缩短运行时间。离线排序和实测选优各自记录。实测选优成功不能代替对预测准确度的检验。

## 1. 从输入到最终 XML

1. **按标称参数初始合成。** `solve` 先用拓扑声明的启动时延、每字节成本、局部代价与共享资源容量生成候选。即使传入 `--model`，也在这一阶段完成后才载入。保留默认 atom 路径。可选 `atom.strategies.symmetric_sketch` 使用 hierarchy 的自动分解，生成带参与者、贡献集合和前驱的网络操作，调用同一套降低、检查和修复流程。
2. **在线测量。** `sketch.calibration.granularity=per_link` 按有向 rank 对和原语独立测量。AG 测每个 send 和每个 rank 的 copy。AR 还测每条边的 receive-reduce-copy（rrc）和本地 reduce。直接测量覆盖输入中声明的所有有向边，包含当前 XML 没有选到的边。多 channel 的并发服务另测，不把一条边的系数复制给另一条。也可单独运行 `calibrate` 保存模型。
3. **用校准模型重新验证和预测。** 对原 XML 按实际分轮执行精确事件回放，用序列化十进制值对应的有理数处理并发、启动和剩余字节。离线使用校准模型。符号执行、BDD、值版本、内存覆盖、端点配对、依赖死锁、XML 容量和运行时兼容检查仍在原流程。可选 `runtime.output_homes=causal` 根据依赖顺序复用输出位置，仍经存储验证。
4. **选优和局部修复。** `initial_ranking` 在原生实测选优之前记录各个不同 XML 的预测时间、分轮、覆盖率和缺失组合。启用原生测量时，可以让预测前 K 个不同 XML 依次挑战当前版本。新版本必须通过正确性、完整原生因果 trace、配对统计和最小收益门槛。搜索的第一轮允许实测推翻预测。之后仍以符号热点引导局部 SCIP 求解及回放，模型更新后在同一版本上重评双方。可选 `repair.replay_selection` 先用精确回放筛选局部候选，`symbolic.max_hotspot_candidates` 限制分析量。有限预算会缩小搜索范围。
5. **输出。** 查看 `best/accepted.json`、`run-summary.json`、`events.jsonl`、`models/` 和 `reports/`。只有 `accepted` 的可执行候选才用于部署。保留原始测量、拟合和检查记录，单独核对 `model_coverage` 和 `optional_failures`。

### 实际传输粒度

代码使用环境变量 `NCCL_BUFFSIZE`，值为十进制字节数字符串。对于此版本的 Simple、单步 `cnt=1`，设元素宽度为 e 字节、buffer 为 B、XML 的 `nchunksperloop` 为 n。

- M 沿用输入定义，取每 rank 的 `total_size_bytes`。令 D 表示 nccl-tests 表格中的 size，AG 使用全局输出量 D = M × ranks，AR 使用 D = M。
- 逻辑块 S = D / n，需要整除且按元素对齐。物理步长上限 C = floor(floor(B / 8) / e) × e × 4。常用对齐配置下 C = B / 2。
- 每个 TB 循环 ceil(S / C) 次，末轮为 S − (轮数 − 1) × C。每轮重放同一组依赖，计入发送、接收端各自的 TB 回绕依赖。没有额外的全局轮次屏障。平均归约的最终缩放只计算一次。
- 举例，AG 的 D 为 256 MiB、n 为 64、B 为 4 MiB 时，每块 4 MiB，分两轮各 2 MiB。AR 的 D 为 512 MiB、n 为 32、B 为 16 MiB 时，每块 16 MiB，分两轮各 8 MiB。channel 数不会再除到单块字节数上。

实现见 [MSCCL 解释器](../third_party/msccl/src/collectives/device/msccl_interpreter.h)、[启动条件](../third_party/msccl/src/enqueue.cc)、[步长计算](../vericcl/xml/capacity.py)和[物理事件展开](../vericcl/performance/rounds.py)。任意非标准 B 还要满足运行时线程对齐和容量条件。AG 先试 4194304，AR 先试 16777216，可在各自范围内另测更小值。每次更改 B 都要重新校准，不能直接沿用另一档模型。

## 2. 如何运行

先按 [README](../README.md) 准备一致的 Linux、MPI、带补丁的 MSCCL、探针和 trace 驱动。四份输入必须与实际机器对应，包括 rank 到主机和 GPU 的映射、网卡、容器内路径、物理共享资源、测量和清理预算。在仓库根目录运行以下 Bash 示例。变量 CASE 指向已准备好的案例名，INPUT 指向四份文件所在的目录。样例保留用户给定的 S 和消息大小。

```bash
: "${CASE:?set CASE}" "${INPUT:?set INPUT}" "${RUN:?set RUN}"
base=(--case "$CASE" --override-input
      --topology "$INPUT/topology.json" --sketch "$INPUT/sketch.json"
      --atom "$INPUT/atom.json" --runtime "$INPUT/runtime.json")
# AllGather. Use 16777216 for the AllReduce experiment.
B=4194304
shape=(--set 'atom.strategies.symmetric_sketch="portfolio"'
       --set 'runtime.output_homes="causal"'
       --set 'sketch.solver.channel_candidates=[2,4,8]'
       --set sketch.solver.max_channels=8
       --set sketch.symbolic.enabled=true
       --set sketch.repair.replay_selection=true)
probe=(--set 'sketch.calibration.granularity="per_link"'
       --set "runtime.environment.NCCL_BUFFSIZE=\"$B\""
       --set sketch.calibration.chain_max_bytes=16777216
       --set sketch.calibration.mode_passes=2)
python -m vericcl solve "${base[@]}" "${shape[@]}" "${probe[@]}" --run-id "$RUN" \
  --set sketch.calibration.enabled=true \
  --set sketch.trace_and_measure.enabled=true \
  --set sketch.trace_and_measure.initial_shortlist=12
```

若未准备好完整 trace 驱动，可关闭 `sketch.trace_and_measure.enabled`，此时只用预测比较。校准和 trace 是独立开关。配置过小的时间预算或 trace 容量可能使测量无法完成。旧配置未启用 `per_link` 时沿用原有校准模式。

```bash
# Offline solve with a saved calibrated model, with a fresh nominal synthesis.
: "${MODEL:?absolute path to models/cost-VERSION.json}"
python -m vericcl solve "${base[@]}" "${shape[@]}" "${probe[@]}" \
  --run-id "${RUN}-offline" --model "$MODEL" \
  --set sketch.calibration.enabled=false --set sketch.trace_and_measure.enabled=false
```

要在线复用并补测缺失项，改为启用 calibration。对已有 XML，使用 README 的 `verify --model` 及匹配的 sidecar，配合 `--tune` 继续修复。导入时核对模型内容摘要、声明拓扑、rank 映射、环境、协议、数据类型、归约、路径、拟合阈值及采样配置。在线复用带跨机记录的模型时，会在参与主机重新读取 RDMA 设备和 PCIe 协商信息，发生变化就拒绝混用。纯离线模式只检查保存的配置和数据，无法判断机器当前状态。模型文件应来自可信运行。

单独检验旧 XML 时，必须提供产生它的完整请求，包括所有覆盖参数。sidecar 的输入摘要会随参数变化。其 `model_version` 记录生成时的模型，重新评分的版本看 `best/accepted.json` 的 `model_version`。下面展示原请求开启校准、关闭 trace 的情况。此时 `verify --model` 使用绑定的逐链路模型，无需关闭原配置中的校准开关。若原请求开启 trace，仍会进行原生测量。需要进一步校准与修复时用 `--tune`。

```bash
# Same effective request as the original solve, including any other overrides.
python -m vericcl verify "${base[@]}" "${shape[@]}" "${probe[@]}" \
  --run-id "${RUN}-check" --model "$MODEL" --xml "$XML" --sidecar "$SIDECAR" \
  --set sketch.calibration.enabled=true --set sketch.trace_and_measure.enabled=false
```

### 如何选初始结构

| 设置 | AG | AR |
|---|---|---|
| `rail` | 跨节点按对应 GPU 传输，节点内广播 | 节点内归约，节点间递归倍增，再节点内广播 |
| `tree` | 不适用 | 轮换树根，跨节点归约后广播 |
| `weighted` | 根据声明的有向代价和负载构造局部树 | 加权局部树与跨节点树组合 |
| `locality` | 先在低代价连通区域扩散，再跨慢链路 | 按反向边构造归约树，跨机用轮换树，最后沿正向树广播 |
| `portfolio` | 比较 rail 与 weighted，节点内链路代价不同时增加 locality | 多节点比较 weighted、tree 和 rail，节点内链路代价不同时增加 locality |

该分支的对称结构要求自动 hierarchy、每节点等数量且 rank 连续、多节点时全部 GPU 可作网关，具备所用有向边。AR 的 S 需让切片数能按节点内 GPU 数等分，当前两种 AR 跨机结构都要求节点数为 2 的整数次幂。若用户指定 S 就保持 S。未指定时 portfolio 还探索每组 4、8、16 个 tile 的整除划分。搜索使用允许的 1、2、4、8 通道，与用户给定范围求交，降低后再检查 XML 的实际通道数。形状不满足时可沿用原有通用合成路径，省略 `symmetric_sketch`。

## 3. 逐链路拟合和共享带宽

- 一个方向的一个原语有独立的启动项 α 和每字节成本 β。按稳定轮内原生样本中位数拟合 T(s) = α + βs，以相对残差检查。每组至少三个按元素对齐的不同测点，各点保持相同的 B 和链深。在默认倍增网格上只重测缺失的点。分段结果必须通过不同测量 ID 的独立确认。未通过的区间保留缺失记录。
- 对本地 copy、reduce，若至少三个大小没有合格的线性拟合，逐链路模式会独立复测。两个批次分别通过稳定性及数值检查，同一大小的两个中位数差除以较小值必须不超过原残差门槛。所有点均满足才保存，大小域严格为单点。以 α = 0、β = 两个中位数的平均值 / 字节数编码该点总耗时。模拟中本地原语独立计时，这组参数不用于估算网络速率或推断未测大小。
- v5 的共享枚举确实同时涉及多 channel 和多 size。每条链路尝试从 1 到合法上限的并发宽度，共享资源的每对链路按相同宽度一起测，每种模式再遍历 payload 集合。验证器还能给出实际启动和传输时遇到的异宽、非连续 channel、混合 send/rrc 及多边组合。校准时可能有 3、5、6、7 条活跃流，这不增加同通道数的候选 XML。
- 默认 `solve` 使用 `observed`，合并全部候选的实际模式，逐链路测量后再次回放寻找新增模式。设 `mode_policy="full"` 可保留原始完整枚举并追加实见组合。独立 `calibrate` 没有候选，默认采用完整枚举。这里的完整只指原有枚举域，不覆盖一切可能的同时活跃子集。
- 只在试跑时设 `mode_limit`。它限制每轮新增并发组合，不限制独立服务和每个组合的大小集合。预算不足时优先覆盖不同共享资源，优先尝试接近两条边各两个 channel 的原有组合，再轮流覆盖不同端点。显式 full 不允许设置上限。用 `per_link_plan` 核对省略量，`reports/per-link-*.json` 只说明实际请求的覆盖。删减组合是否损失精度，要用相同 XML 集和独立实测复核。
- 并发 profile 精确匹配流、channel、经过的资源及有效大小。对同一资源，只累加同一个合格向量中经过它的流速率，再对向量取峰值。这个值是实测支持的容量下界。没有匹配向量时按资源共享进行估计并标记部分覆盖。用 `resource_max_measured_flows` 检查并发证据，用 `nominal_only_resources` 检查完全没有实测支持的部分。只有单流数据时，对多流的外推可能明显偏低。
- 多个任务在 MPI 会话中批量执行，同一 XML 复用 communicator，每 64 组完整大小序列批量合并模型。预算耗尽时保留已合格批次。遇到清理状态或 GPU 释放未确认时停止继续测量。复用只跳过已在适用范围内合格的物理成本。

### 3.1 在相同设备或设备子集上复用逐链路模型

`solve`、`verify` 和 `calibrate` 可以追加 `--reuse-per-link 来源输入目录 来源模型文件`。目标输入仍为原来的四个文件，须启用 `calibration.enabled=true` 和 `granularity=per_link`。来源目录包含生成该模型的 `topology.json`、`sketch.json`、`atom.json` 和 `runtime.json`。若源任务使用过命令行覆盖，应提供应用覆盖后的四份配置。来源模型可取一次成功运行的 `models/cost-*.json` 中与验收记录版本相同的模型文件。不要选差异或组件报告。

以下示例使用已设定的 `SMALL`、`LARGE` 和 `MODEL` 路径。大、小任务只需能访问同一套物理设备中的相应子集。复核只在目标任务分配的 GPU 上运行。

```bash
.venv/bin/python -m vericcl solve --project-root "$PWD" --case subset --run-id try01 \
  --topology "$SMALL/topology.json" --sketch "$SMALL/sketch.json" \
  --atom "$SMALL/atom.json" --runtime "$SMALL/runtime.json" \
  --reuse-per-link "$LARGE" "$MODEL"
```

`solve` 先按标称参数合成，再在在线校准入口处理来源模型。`verify --tune` 可使用同一参数进行带修复的验证。只读离线复验可直接使用已绑定目标拓扑的 `--model`，两个选项互斥。Python 调用方可向 `WorkflowServices(subtopology_sources=...)` 传入按优先级排列的 `SubtopologySource(inputs, model)` 序列，优先选择完整覆盖目标单流的来源。每次只选一个来源。

- 以主机和设备号定位，核对诱导有向图、物理路径、局部参数和共享资源成员。完整保留各探针的相对 rank 顺序、方向、原语和 channel。4×8 中的 rank 16–31 可变成 2×8 的 0–15。涉及 rank 0–15 的原四机并发向量整组排除。
- 逐链路代价的自变量是一次传输的实际字节数。总消息量决定分块、尾段和轮数。默认 `per_link` 探针从 128 KiB 起按两倍递增，直到不超过 Simple 单步上限的最大二次幂。4 MiB 缓冲下为 128、256、512 KiB、1、2 MiB。16 MiB 缓冲另含 4、8 MiB。相同缓冲的所有总消息量使用同一组测点。给 `sketch.calibration.payload_sizes` 指定这组值也会启用同一策略。显式指定其他测点或缓冲容不下至少三个倍增点时，沿用可配置的物理分块和尾段测量策略。不同缓冲、数据类型、归约、采样设置和运行环境分别测量。
- 使用倍增网格时，AG 和 AR 自动初始分区优先减少切片数，修复阶段的连续细分及重新分区均以 128 KiB 为下限。显式给出的初始切片仍按输入处理。若每卡输入本身小于下限，或存在不在拟合有效区间内的尾段，应单独配置可测的物理尺寸并核对覆盖。网格外的标称回退不计为实测。
- 默认逐段检查 24 小时有效期，始终按原始时间计。目标原生探针检查 GPU UUID、PCI 地址、网络、运行库、驱动和探针身份。核对每条跨机 send 的大块服务时间、每种原语的代表点及每个有向主机对的短 send。相对偏差超过拟合门槛时单独复测一次。身份不符或偏差持续时退回完整校准。清理或 GPU 释放证据不足时终止。
- 只导入完整覆盖目标尺寸序列的服务或完整向量。单点保持单点，禁止跨缺口外推。保留测量时间，来源标记为 `history`，原始签名须可用当前设备复算。按新编号生成适用性签名、流与资源成员和模型版本。只用保留向量重建共享资源容量。整轮残差、轨迹、调优结果和 XML 由目标任务独立生成。
- `reports/subtopology.json` 记录来源、命中、重映射和抽测。`reports/per-link-*.json` 记录此次实际新测项。检查 `models/<版本>.json` 的 `metadata.subtopology_v1` 和 `nominal_only_resources`。即使单流全部覆盖，候选仍可能出现需要新测的并发模式。

## 4. V100 实测和回归

### 4.1 计分与复核

测试使用 V100、CUDA 12.8 及 MSCCL 0.7.4（基于 NCCL 2.12.12）。以 `Simple`、float32、每 GPU 一个 rank 运行 nccl-tests。AG 不归约，AR 取 sum。保留原地结果的时间和 algbw，单位分别为 μs 和十进制 GB/s。对每份 XML 取 5 个批次的中位数。两侧错误数都要求为 0。预测来自原生选优前的 `initial_ranking`，按 XML 的完整 SHA-256 去重。排序用 Kendall τ-b，时间 MAPE 为每份 XML 的 |预测耗时 / 实测耗时 − 1| 的平均值，首选损失为 1 − 预测首选的实测带宽 / 最高实测带宽。两种误差均以百分比表示。带宽相同按并列处理。

每个候选使用独立日志。先在所有参与节点核对 XML 路径和哈希一致，再将 `sha256sum "$MSCCL_XML_FILES"` 的输出放在日志第一行。设置 `NCCL_DEBUG=INFO`、`NCCL_DEBUG_SUBSYS=INIT,ENV`，将这些设置及协议、buffer、网卡、XML 路径传递给全部 rank。每次只测一个 size，日志中保留 nccl-tests 完整输出。对单次 solve 的全部初始候选执行以下命令。

```bash
python tools/rank_inplace.py "$RUN_DIR" "$LOG_DIR"/*.log --repeats 5
```

[核验工具](../tools/rank_inplace.py)按主机名与进程号关联初始化和 XML 记录，要求每个 rank 完成初始化、加载并连接一个算法，匹配 GPU 序号、主机分组、配置的 HCA、协议和 buffer。核对测试头、NCCL 版本、元素数、数据类型、操作和带宽换算后，才汇总所有候选。日志中的主机名和配置里的地址可以不同。复现实验时须另行检查实际主机对应关系和远端文件哈希。这里的日志格式针对当前运行时。单独的 `nccl-tests` 日志可核验初始化和数值，逐调用的执行路径需结合原生 trace 判断。

### 4.2 标称设备参数与在线测量

node4 放置 rank 0–7，node3 放置 rank 8–15。两台机各有两组 NV2 全连接的 GPU，分别是 0–3 和 4–7。跨组经过 PCIe。检查了各机 `/sys/class/infiniband/<HCA>/ports/1/{rate,state}` 和 `device/current_link_{speed,width}`。

| HCA | 端口标称速率 | node4 主机 PCIe | node3 主机 PCIe |
|---|---:|---:|---:|
| ib_0 | 100 Gb/s EDR | 8 GT/s ×16 | 8 GT/s ×16 |
| ib_2 | 100 Gb/s EDR | 2.5 GT/s ×4 | 8 GT/s ×16 |

两种链路信息分别描述外部端口和主机连接。实测 PCIe 状态用于识别部署差异，决定哪些数据能一起使用。α、β 来自固定 HCA 设置下各原语的实际时间，包含该路径上生效的主机中转、协议和并发开销。100 Gb/s 只表明端口标称等级。不能用 12,500 B/μs 代替各条路径的测量。

[早期双网卡试跑](v100-per-link/dual-hca.json)允许 `ib_0,ib_2`。在全连接逻辑拓扑上，240 条发送方向和 16 个 copy 共 768 个大小点通过，随后因该拓扑与实际共享资源不同而中止额外 8 组并发探针。这份模型只用来检查链路差异。按 α + βs 的斜率换算，0→8 为 884 B/μs、8→0 为 888、7→15 为 2,920、15→7 为 3,444、0→1 为 27,068、0→4 为 11,982。1/β 是拟合的渐近速率。端到端带宽还取决于启动、流量分配和其他传输。该次 AG、AR 各测一份专用 XML，分别为 1.51、0.84 GB/s，测试参数为 `-w 5 -n 20 -N 5 -c 1`。下面的单网卡组独立评分。

### 4.3 单机两卡的共享组合对照

node131 上选择同一对 NV2 相连的 GPU。D 均为 128 MiB，独立 nccl-tests 参数为 `-w 5 -n 20 -N 5 -c 1`。AG 用 B = 4 MiB、n = 16、4 轮，每次探测 20 次启动、5 次预热、20 次计时。AR 用 B = 16 MiB、n = 8、2 轮，分别为 10、5、15 次。两个算子分别取 0.5/1/2 MiB 和 2/4/8 MiB。AG 收集一次实际并发组合，数量上限 1000 未触发。AR 收集两次，第二次根据校准后的回放补测。对照的 full 包括原有完整枚举域和实见模式。两组均通过所有请求大小的资格检查。

| 运行 | 初始 XML 数 | 探测任务数 | 在线耗时 s | τ-b | 耗时 MAPE | 首选损失 |
|---|---:|---:|---:|---:|---:|---:|
| [AG 实见](v100-per-link/1x2-ag.json) | 3 | 30 | 29.47 | 1 | 14.26% | 0 |
| [AG 全枚举](v100-per-link/1x2-ag-full.json) | 3 | 54 | 54.54 | 1 | 14.50% | 0 |
| [AR 实见](v100-per-link/1x2-ar-observed.json) | 2 | 141 | 57.21 | −1 | 21.74% | 29.93% |
| [AR 全枚举](v100-per-link/1x2-ar-full.json) | 2 | 219 | 97.47 | −1 | 21.80% | 29.93% |

这组实验中在线耗时分别减少约 46% 和 41%，两个策略的排名一致，时间误差相近。AG 的 8、4、2 通道中位数分别为 84.36、84.20、77.97 GB/s。8 与 4 的差距仅 0.16 GB/s。AR 的 2、4 通道分别为 40.49、28.37 GB/s，两种离线排序都把 4 通道放在前面。两份候选只构成一个序对。

另一次 [AR 有限预算实验](v100-per-link/1x2-ar.json)每轮最多测 4 个共享组合。离线预测 4 通道 2,938 μs、2 通道 3,009 μs。启用原生 trace 和配对挑战后，2 通道通过完整性和统计检查，8 对全部获胜，配对耗时改善中位数 24.31%，p = 0.00390625，门槛 0.025。最终接受 2 通道。配对统计使用原生驱动，独立带宽复核使用 nccl-tests。详见[单机检查与配对记录](v100-per-link/node131.json)。

### 4.4 双机十六卡的候选与实测

两机锁定 `NCCL_IB_HCA=ib_0`，设 `NCCL_ALGO=MSCCL,RING`。每机 8 个 rank，跨机只在同序号 GPU 间直接连边。声明 112 条机内有向边和 16 条机间有向边。为验证算法构造独立案例，初始模型采用 NV2、跨组 PCIe、跨机、主机中转各 45,000、9,000、11,500、14,000 B/μs 的声明值。校准时独立测量。AG 用 D = 256 MiB、n = 64、B = 4 MiB，AR 用 D = 512 MiB、n = 32、B = 16 MiB。两个算子都运行两轮。固定 `-g 1 -w 3 -n 5 -N 5 -c 1`，单次指定相同的起止 size。审计样本中，AG 9 个候选与 AR 12 个候选共 105 个原地批次均通过数值检查。新增 AG 首次部署时有一端缺文件，该次初始化失败，作废后在两端核对哈希并重跑。

控制分区与通道集不变，新增 `locality` 后，每种算子多出 2、4、8 通道各一份。[逐 XML 统计](v100-per-link/loop-counts.json)一个逻辑循环中的发送端 `s` 步，跨组计数由 AG 的 512 和 AR 的 512 或 608 降到 128，跨机发送均为 64。AG 每个块只需在每台主机跨组一次，AR 的节点内归约和广播各跨组一次。这减少了低带宽 PCIe 路径上的传输。增加 channel 可以提高并发，也会增加活跃 TB 和共享链路上的竞争。实测支持优先选这个结构，通道数的具体收益仍随机器和规模变化。

| 算子 | 加入前最优中位数 | 新 2 通道 | 新 4 通道 | 新 8 通道 | 新旧最高值之比 |
|---|---:|---:|---:|---:|---:|
| AG | 0.74 | **3.53** | 2.10 | 2.12 | 4.77× |
| AR | 0.53 | **1.62** | 1.29 | 1.28 | 3.06× |

单位为 GB/s。AG 优胜 XML 的 SHA-256 前缀为 `5495ac16`，AR 为 `0071021b`。加入前的分母分别来自[六份 AG](v100-per-link/2x8-ag-base.json)和[九份 AR](v100-per-link/2x8-ar-base.json)的实测最高中位数。这些对照与新增候选都用本分支在 V100 环境生成。该比值衡量固定候选集合中加入结构的收益，无法直接解释为相对原版 v5 或标准 NCCL 的提升。

### 4.5 固定候选集比较预测

以下标称列只作消融。逐链路列才是在线校准后的离线结果。两种排名使用同一批实测，测试日志不参与 α、β 拟合。校准每任务启动 6 次、预热 3 次、计时 6 次、最多 3 轮，CV ≤ 0.05、相对残差 ≤ 0.10、链深 2、链字节上限 16 MiB。AG 的三个基本大小为 0.5/1/2 MiB，AR 为 2/4/8 MiB。每轮选 6 个共享组合、1 轮。初次带修复的运行开启符号分析，最多检查 2 个热点，局部候选批次为 1，关闭分区细化，最多 1 轮修复。为隔离离线排名，双机实验关闭原生候选挑战，另用 nccl-tests 复核。

| 算子和模型 | XML 数 | τ-b | 时间 MAPE | 首选损失 |
|---|---:|---:|---:|---:|
| [AG 初始参数](v100-per-link/2x8-ag-nominal.json) | 9 | 0.820 | 85.91% | 0 |
| [AG 逐链路首轮](v100-per-link/2x8-ag-calibrated.json) | 9 | 0.794 | 61.14% | 0 |
| [AR 初始参数](v100-per-link/2x8-ar-nominal.json) | 12 | 0.302 | 78.94% | 0 |
| [AR 逐链路首轮模型离线重放](v100-per-link/2x8-ar-calibrated.json) | 12 | 0.397 | 50.86% | 0 |

首轮 AG 对最快 XML 预测 80.88 ms，实测 76.09 ms。AR 对最快 XML 预测 331.79 ms，实测 332.35 ms。两组对照在候选扩充后都选中最快者，最直接的性能收益来自候选结构的改动。校准改善了耗时误差和 AR 排序，AG 排序略有下降。慢候选存在显著低估。例如 AG 的 `8d65e60f` 预测 86.96 ms，而按中位数计算的实测带宽只有 0.74 GB/s。对跨组流量及高并发的代价刻画仍不足，模型覆盖范围内的精确事件计算也受此限制。

[AG 早期试验](v100-per-link/2x8-ag-pilot.json)从并发数大的模式开始，6 个共享组合均未通过。当时的共享容量估计保留了标称下限。[相同数据按测量峰值重算](v100-per-link/2x8-ag-refit.json)后，时间 MAPE 从 89.25% 降到 77.58%，首选损失从 1.35% 上升到 16.22%。因此有限预算调整为优先覆盖不同共享资源，并保留不设上限的实见模式和完整枚举选项。新 AG 首轮从 199 个实见组合中选 6 个，5 个通过。AR 用[原 9 份候选的测量](v100-per-link/2x8-ar-pilot.json)，从 2,152 个组合中选 6 个，5 个通过，再用保存的模型对扩展后的 12 份排序。两者都只覆盖了部分共享情况。

补测与复验按以下顺序完成。

1. 检查所有独立成本。AG 首轮 245.15 s，144 项中有一条发送和 16 个 copy 未达标。以 rank 0 为例，0.5/1/2 MiB 时的 copy 中位数为 25.60/37.38/88.36 μs，单条直线无法通过 10% 的逐点残差门槛。采用第 3 节的本地独立复测后，51 个基本点和 48 个确认点合计用时 56.59 s，得到 128 个方向和 16 个 copy 的合格数据。AR 首轮 458.99 s，缺少 8→0 的 send，重试 3 个点用时 13.21 s。最终 128 个 send、128 个 rrc、16 个 copy、16 个 reduce 均覆盖了请求大小。
2. [AG 补测后](v100-per-link/2x8-ag-rechecked.json)与[AR 补测后](v100-per-link/2x8-ar-rechecked.json)的排名及首选损失保持不变，MAPE 四舍五入到两位小数仍为 61.14% 和 50.86%。使用 `mode_limit=0` 补缺，没有提高共享组合覆盖率。AG 首轮缺少的是 16 条跨机边各 2 个 channel 的组合。AR 缺少一个 4 流 rrc 组合。每个候选的 `unmeasured_modes` 还包括超出这轮预算的状态。
3. AG 首轮分析曾在复用符号执行缓存时提前报告预算耗尽。修复后，BDD 可达性检查使用当前阶段的时间预算，保留缓存中的 BDD。双机离线重放把每轮验证预算设为 360 s，加载合格模型，两组均进入热点分析与局部求解。每组尝试一轮，均返回 `no_proposal`，保留初始排名第一的版本。两次离线排名与对应补测后的排名文件逐字节相同。[node3 再次核验](v100-per-link/readback.json)保持最初生成 XML 时的输入和 sidecar，加载保存的模型，得到相同耗时，未发起探针。
4. [相邻时段复测](v100-per-link/retest.json)固定此前两个集合的最高者，先新后旧各重跑 5 批。AG 为 3.54 对 0.74 GB/s，AR 为 1.66 对 0.54 GB/s。复测只用来检查结论方向，不参与拟合和重新选择。

### 4.6 网卡选择和已有模型复用

同一份双通道 AG（`8d65e60f`）在 16 张 V100 上控制 D = 256 MiB、B = 4 MiB 和测试参数不变，只改变允许的 HCA。16 个 rank 均显示相应的接口列表。单 `ib_0` 的原地带宽依次为 0.76、0.74、0.72、0.77、0.73 GB/s，允许 `ib_0,ib_2` 后为 0.74、0.74、0.75、0.72、0.73 GB/s，中位数同为 0.74。多网卡可见不代表每条流用到了两张网卡。仅凭这项对照，无法把该 XML 的瓶颈归因于 `ib_2`，也无法外推其他 XML 的网卡选择。

双机各两卡另做一次复用检查。固定 `ib_0,ib_2`，12 个有向 send 全部合格。首次 4 个本地 copy 因稳定性不足而未通过，所选 2 个共享组合中 1 个合格。导入模型后重新读取两台主机的设备身份和协商值，设 `mode_limit=0`，只重试 4 个 copy 的 12 个大小点。复测仍未达标，保留旧模型及部分覆盖状态。详见[链路、拟合和对照数据](v100-per-link/link-evidence.json)。三次使用双网卡的试验分别针对不同的拓扑、算法或 GPU 数，应分开看。

### 4.7 参考 XML 的可达性

在 node131 上仅用 CPU 检查历史目标结构，使用原归档的拓扑和切片配置，通过可选覆盖指定 `hierarchy`、下表结构、通道和 `output_homes=causal`。对 AR 需明确选择 `tree`，归档中的 `rail` 不产生相同字节。三份结果均与参考 XML 的 SHA-256 一致。[检查记录](v100-per-link/node131.json)给出完整摘要、输入大小、分轮和验证状态。

| 参考 | 结构 | 通道 | D | n | S | 测算 B | 每步上限 | 轮数 | SHA-256 前缀 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| AG 2×8 #5 | rail | 8 | 2 GiB | 128 | 16 MiB | 4 MiB | 2 MiB | 8 | a49a3ca1 |
| AR 2×8 #7 | tree | 8 | 2 GiB | 128 | 16 MiB | 16 MiB | 8 MiB | 2 | e07453a5 |
| AG 4×8 #1 | rail | 4 | 2 GiB | 512 | 4 MiB | 4 MiB | 2 MiB | 2 | 60068734 |

这里验证在指定参数下能合成到相同结构。未在 node3 或 node4 跑这些参考 XML，未连接 A100。4×8 AG 的 B 是用于分轮核对的设置。实际部署要用目标机器独立校准。

### 4.8 回归检查

以构建了本分支原生模拟器的工作目录运行。单独准备干净的 MSCCL 参考源码，固定到 b23e9cd5，将 `VERICCL_MSCCL_REFERENCE_ROOT` 指向该目录。回归命令为 `python -m pytest -q tests --ignore=tests/hardware --tb=short -rs`。实际 GPU 数据来自上面的独立试验。

- node3、node4 在最终代码上各通过 2,348 项，无跳过。另在未构建原生库的源码副本做过检查，四项原生模拟器测试会跳过，因此正式结果采用构建后的运行。
- node131 在调整本地非线性计时、BDD 缓存预算和保存模型复验之前完整通过 2,344 项。最后三处改动后，三台均通过 322 项在线校准、符号验证、物理回放、局部修复、候选和排名专项测试，以及 44 项打包与命令集成检查。两组有重叠，单独计数。

## 5. 使用边界与建议

- 评价范围是固定 D、B、映射及 HCA 下通过检查的有限集合。新增方案根据先前观察到的跨组开销设计，原候选与新增候选分批运行。相邻时段复测能检查趋势，仍欠缺随机顺序、多轮跨时段以及其他机器上的验证。本文没有给出全局最优性证明。
- 逐方向独立测量、共享组合测量、完整执行测量是三个不同层次。单向斜率、端口速率和应用 algbw 含义不同。独立成本全部合格时仍可能出现未覆盖的共享资源争用、运行时排队及 GPU 执行开销。首选正确和整组排名、绝对时间误差也需分开评价。
- 生产部署建议先用 `observed` 和至少两次模式收集，不设 `mode_limit`，保留原生选优。校准量受声明边数、候选数、并发组合及 payload 数量影响。若预算受限，先保存已通过的成本，在同一部署下导入并补测。设定上限后，以相同候选集对比实见和全枚举策略，再判断是否采用。单机两卡的节省比例不能外推到 16 卡，更不能据此保证缩减枚举对所有拓扑均无损。
- 在目标环境重新检查 GPU 连通性、网卡到主机 PCIe 的实际协商状态、rank 与网卡映射、驱动、通信库版本、测试的 size 和 B。分别校准每套配置。首次比较保留 2、4、8 通道，记录同一模型的初始排名，再用完整测量比较。固定 S 可能使部分通道数不可实现。需要扩大分区搜索时，允许 S 自动选择。声明的路径若与真实布线不符，单靠逐链路拟合无法纠正共享关系。
- 精确回放目前针对本分支生成的 Simple、单步单块 XML，展开超过 100 万个物理操作会停止。局部修复的热点数量和轮次只约束搜索。完整性、语义、因果、死锁、存储及运行时检查仍按各自契约执行。测试覆盖已声明的浮点容差，数值抽检以当前数据类型和算子为限。
