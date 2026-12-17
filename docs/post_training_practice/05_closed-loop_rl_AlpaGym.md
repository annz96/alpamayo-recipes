# 05. 基于重建的闭环强化学习训练实践与性能优化

## 5.1 系统架构与闭环训练流程

闭环强化学习（RL）的训练样本来自策略在仿真器中运行的 episode。AlpaGym 协调三项工作：在重建场景中渲染传感器观测、用当前策略在线推理，以及在多机多卡上更新策略。本章以基于场景重建的闭环训练为例，介绍这三项工作如何衔接、如何定位瓶颈，以及如何验证优化收益。

### 5.1.1 整体架构

AlpaGym 将控制面和执行面分开。

- **控制面（Host）**负责配置、启动和监控。它包括 CLI 与 Hydra 配置、AlpaSim checkout 管理、SLURM 提交、运行生命周期管理和 Prometheus 遥测。在 SLURM 集群上，登录节点负责提交，分配到的节点执行作业。
- **执行面（GPU 容器）**由以下三个组件协作完成仿真与训练，通信关系见图 5-1。
  - **Cosmos-RL** 调度闭环 RL 的外循环，包括 rollout、训练和权重同步。其组件包括基于 Redis 的 Controller、执行 GRPO 更新的 policy trainer 和运行策略推理的 rollout worker。
  - **AlpaSim** 推进 episode，由 Wizard 启动 NRE 渲染器、physics 和 runtime 等服务。
  - **AlpaGym** 实现 Cosmos-RL 的 rollout worker 和 policy worker，并连接 Cosmos-RL 与 AlpaSim。

![AlpaGym 执行面组件与通信协议](assets/alpagym_execution_architecture.png)

**图 5-1 AlpaGym 执行面组件与通信协议。** AlpaSim 与 rollout worker 通过 gRPC 交换传感器数据和驾驶动作。NCCL 传输 episode 数据与模型权重，Cosmos-RL Controller 通过 Redis 协调两侧。

**Rollout cell** 是 rollout 侧的部署单元。一个 rollout worker、NRE 渲染器和 physics 服务共用一张 GPU，AlpaSim Wizard 管理该 cell 的仿真服务（表 5-1）。推理与渲染共用 GPU，后续的并发和资源争用分析以 cell 为单位。

**表 5-1 Rollout cell 的组件构成**

| 组件 | 所属 | 作用 |
| --- | --- | --- |
| Rollout worker | Cosmos-RL 定义的角色，AlpaGym 实现 | 运行策略推理，并起 gRPC 服务供 AlpaSim 调用 |
| NRE 渲染器 | AlpaSim | 基于 3D Gaussian Splatting（3DGS）的场景渲染 |
| physics 服务 | AlpaSim | 自车动力学推进 |
| Wizard | AlpaSim（启动器，由 Host 为每个 cell 启动一个） | 拉起并管理该 cell 的渲染器、physics、runtime 等 AlpaSim 服务 |

一个 rollout cell 对应一个 rollout worker。讨论任务领取和策略推理时，用 rollout worker 指对应进程。讨论 GPU 分配和资源争用时，用 rollout cell 指整套部署单元。

各组件通过以下协议交换数据。

- AlpaSim 与 rollout worker 通过 gRPC 双向通信。Worker 启动的 `EgodriverServer` 接收 AlpaSim 每个仿真 tick 发来的传感器数据，再将推理得到的驾驶动作返回给 AlpaSim。
- Episode payload 经 NCCL 从 rollout worker 送到 policy trainer，模型权重沿反方向传输。
- 图中的 Orchestrator 是 Cosmos-RL 的 Controller，通过 Redis 上的自定义协议协调 rollout worker 与 trainer。

### 5.1.2 启动与控制流

启动流程在每次作业开始时执行一次。图 5-2 以两节点、16 张 GPU 的 SLURM 运行举例，其中 4 张 GPU 分配给 policy trainer，12 张分配给 rollout cell。

![启动与控制流时序](assets/alpagym_startup_sequence.png)

**图 5-2 启动与控制流时序。** 两节点 SLURM 作业中，AlpaSim 服务就绪与 Cosmos-RL 启动并行，随后建立 gRPC 和 NCCL 通信并完成首次权重同步。

启动顺序如下。

1. **准备与提交**。在登录节点，Hydra 组合配置并将其保存到本次运行的目录，再生成并提交 `sbatch` 作业。本地运行跳过这一步。
2. **解析 AlpaSim checkout**。作业开始后定位并缓存 AlpaSim 代码。
3. **规划拓扑、准备镜像**。根据分配的主机和每节点 GPU 数，为 policy trainer 和 rollout cell 分配 GPU，并导入容器镜像。GPU 分布见图 5-3。
4. **启动遥测**。启动 Prometheus。遥测启动失败时，作业停止。
5. **启动 AlpaSim Wizard**。Host 为每个 rollout cell 启动一个 Wizard 进程，本例共 12 个。每个 Wizard 启动该 cell 的 NRE 渲染器、physics 和 runtime 等服务容器。
6. **启动 Cosmos-RL**。启动 Controller、policy trainer 和 rollout worker。与此同时，Host 后台线程等待各 AlpaSim Wizard 就绪，将 runtime 地址写入运行目录下的文件 registry。两侧并行启动，rollout worker 在读取场景前等待拓扑就绪。
7. **对接 AlpaSim**。Rollout worker 等待 registry 标记拓扑就绪，读取本 cell 的 AlpaSim runtime 地址，并启动 gRPC driver。发出 `simulate` 请求时，附上 driver 地址供 AlpaSim 回调。
8. **同步初始权重**。Controller 将 NCCL 集合点地址写入 registry，policy trainer 与 rollout worker 据此建立通信。初始权重从 policy trainer 同步到 rollout worker（首次 P2R），随后开始生成首批 rollout。

接近作业时限时，SLURM 发出 `SIGUSR1`，运行管理流程清理并重新排队作业，再从最近的 checkpoint 恢复。

**GPU 分布**。图 5-3 展示这个 2B 部署示例。节点 0 放置 4 个 policy trainer 和 4 个 rollout cell，节点 1 放置 8 个 rollout cell。

在 Cosmos-RL 的 disaggregated 模式下，每个 policy trainer 独占一张 GPU。每个 rollout cell 内的 rollout worker、NRE 渲染器和 physics 服务共用一张 GPU。

模型或工作负载改变时，可按[第 5.2.3 节](#523-gpu-平衡配比公式)重新估算配比。

![两节点、16 张 GPU 上的 2B 模型部署示例](assets/alpagym_gpu_allocation.png)

**图 5-3 两节点、16 张 GPU 上的 2B 模型部署示例。** 节点 0 部署 4 个 policy trainer 和 4 个 rollout cell，节点 1 部署 8 个 rollout cell。每个方块代表一张 GPU。

### 5.1.3 闭环 RL 训练流程

启动完成后，系统进入训练循环。在图 5-3 的两节点部署示例中，12 个 rollout cell 并发生成 episode，4 个 policy trainer 消费这些 episode 并更新策略。更新后的权重同步回 rollout cell。

图 5-4 标出训练迭代的七个步骤，下文沿用图中的编号。

![闭环 RL 训练流程](assets/alpagym_closed_loop_training_flow.png)

**图 5-4 闭环 RL 训练流程。** 外循环由 Cosmos-RL 调度，包含场景分发、打分、训练与权重同步。内循环在 rollout cell 内逐 tick 执行策略推理与环境仿真。

**领取与分发（①、②）**

rollout worker 每次向 Cosmos-RL 领取 `cosmos.rollout.batch_size` 个场景（payload）。每个场景展开成 `n_generation` 个使用不同随机种子的 sibling episode，由同一个 rollout worker 在同一个 cell 内运行。不同场景可分给不同的 worker。

一批共 `batch_size × n_generation` 个 episode，全部完成后一起交回。开启 `prefetch_rollout` 时，worker 最多可提前预取两批。实际并发数取决于积压任务数与 `max_concurrent_simulate_calls_per_worker` 的较小值，示例拓扑的并发上限为 4。

**逐 tick 的闭环仿真（③、④）**

内循环以 drive tick 为单位。在策略接管后，每个 tick 执行一次策略推理和一次仿真推进。以默认配置为例，控制周期为 0.2 s，一个 episode 最多 30 个 tick。前 8 个 tick（1.6 s）由真值轨迹驱动以预热，后续最多 22 个 tick 由策略接管。

1. NRE 渲染器按当前自车位姿渲染多路相机图像（默认 4 路 1080p）。
2. AlpaSim 把相机、自车状态、导航信息通过 gRPC 发给 rollout worker 的 `EgodriverServer`。
3. 推理引擎把多个并发 episode 的请求合并成一次批量前向，得到预测轨迹并返回。
4. AlpaSim 按轨迹推进自车，进入下一个 tick。

下一帧观测依赖当前 tick 的策略动作，因此单个 episode 的 tick 按顺序执行。可在同一张卡上并发运行多个 episode 来提高利用率。由于渲染和推理共享 GPU，也可以通过会话启动错峰（start gate）缓解资源争用。

**打分（⑤）**

Rollout worker 就地计算奖励。经 Cosmos-RL 过滤后，奖励随 `EpisodeOutput` 一起传给 policy trainer。表 5-2 给出 `progress_safety` 奖励的各项权重。

`reward = progress − 10 × collision_any − 5 × offroad − 0.01 × distance_to_gt`

**表 5-2 `progress_safety` 奖励项与系数**

| 项 | 含义 | 系数 |
| --- | --- | --- |
| `progress` | 沿真值路径的完成比例（0 至 1），取 episode 末值 | +1.0 |
| `collision_any` | 前、后、侧向任一碰撞记 1 | −10.0 |
| `offroad` | 接触或越过道路边界记 1 | −5.0 |
| `distance_to_gt` | 自车坐标系下与真值轨迹的 XY RMSE | −0.01 |

有效窗口从策略接管（`eval_relevant > 0`）开始，到碰撞、驶出道路或偏离真值轨迹至少 4.0 m 三者中最早发生者为止。窗口外的 step 标记为无效（`step_valid = 0`），不参与梯度。

同一场景的 `n_generation` 个 episode 都完成打分后，Cosmos-RL 计算组内 advantage，再把每条 rollout 及对应的 advantage 送入 Controller 的缓冲区。

**训练（⑥）**

Cosmos-RL 的 Controller 调度训练，由 policy trainer 执行。

1. **触发**。Controller 的缓冲区累计一批 `train_batch_per_replica × policy trainer 数` 条 rollout 后，触发一次训练迭代。按先进先出取出这批 rollout，分给各 policy trainer。同一场景的 rollout 可能被分到不同的 policy trainer。
2. **组装样本**。Policy trainer 将 rollout 展开成逐 step 的训练样本。一个 episode 的有效 step 共用该 episode 的组内 advantage，无效 step 设为 0 且不产生梯度。计算非零组内 advantage 至少需要同组两条 rollout（`n_generation > 1`）。
3. **回放与更新**。按 mini-batch 切分轨迹，用当前权重重新前向，按所选目标函数计算 step 级损失并反向传播。各 policy trainer 同步梯度后更新参数。
4. **同步权重**。更新完成后进入图 5-4 的步骤 ⑦。

一次训练迭代处理一个 global batch。一个 epoch 则遍历整个场景集。

默认使用 `alpagym_grpo` trainer。表 5-3 列出可配置的训练方法。

**表 5-3 可配置的训练方法**

| 维度 | 选项 | 说明 |
| --- | --- | --- |
| 目标函数（`replay_objective`） | `grpo`（默认） | PPO 式比率裁剪，默认 ε = 0.2，`kl_beta=0` |
| 目标函数（`replay_objective`） | `sapo` | 平滑衰减比率，需使用 `alpagym_grpo` trainer，预置配置为 `experiment/sapo` |
| 组内 advantage（`algo`） | `grpo`（默认） | 组内均值居中。默认开启 Dr. GRPO（`unbiased_advantage`），省略除以组内标准差的步骤 |
| 组内 advantage（`algo`） | 自注册算法 | 策略包可在导入时注册算法 |
| 监督联合训练（`supervised`） | 可选 | 在 RL 目标之外联合训练开环 SFT 项，需要策略包提供对应实现 |
| Trainer（`trainer_type`） | `alpagym_grpo`（默认） | 支持无状态轨迹策略，策略包也可提供自定义 trainer |

**权重同步（⑦）**

更新完成后，policy trainer 先把新权重推给一个 rollout worker（P2R），再由这个 worker 向其余 rollout worker 广播（R2R）。R2P 传训练数据，P2R 与 R2R 传权重，三者使用独立的 NCCL 通信器。

Rollout cell 在训练更新期间继续使用旧权重。新权重到达后，推理引擎短暂停顿以写入权重。在一次 2B 实验中，这个停顿平均约 0.2 s。运行中的 episode 等待后继续，因此训练可能消费由旧版策略产生的数据，同一个 episode 内也可能使用多个策略版本。

## 5.2 性能分析

达到目标 checkpoint 的训练成本，可按所需训练迭代数和每次迭代消耗的 GPU 小时估算。

`训练成本（GPU 小时）≈ 达到目标所需迭代数 × 每次迭代的平均 GPU 小时`

### 5.2.1 性能指标

每次迭代的 GPU 小时等于分配的 GPU 数乘以迭代周期（换算为小时）。用训练消费的有效 step 数归一化，可得到 `consumed_steps_per_gpu_hour`，即每个已分配 GPU 小时消费的有效仿真步数。

#### 系统效率指标

`consumed_steps_per_gpu_hour = 窗口内消费的有效 step 数 × 3600 ÷（窗口时长（秒）× 已分配 GPU 数）`

- **有效 step 数**取所有 policy trainer 的 `alpagym_trainer_consumed_steps` 计数器在测量窗口内的增量之和。只计有效窗口内的真实仿真步，跳过填充。
- **测量窗口**可取整次运行或稳态区间。整次运行计入启动与收尾时间，报表应注明采用的窗口。
- **GPU 数**按作业分配总数统计，包含 trainer、rollout cell 和空闲的 GPU。

#### 系统效率的组成

设每次迭代消费的有效 step 数为 `K`，GPU 数为 `G`，迭代周期为 `T_iter`（秒）。

`consumed_steps_per_gpu_hour = K ÷（G × T_iter ÷ 3600）`

- `K` 约等于 global batch 乘以每条 rollout 的平均有效 step 数。提前终止会缩短 rollout，跳过、过期或过滤也会改变最终可用的数据量。
- 在本文每个 trainer 或 cell 占一张 GPU 的拓扑下，`G` 等于 policy trainer、rollout cell 和未使用的 GPU 数之和。
- `T_iter ≈ max(T_trainer, T_supply)`。两侧流水执行时，较慢的一侧决定迭代周期。
  - `T_trainer` 包括 `trainer/step`（数据准备、整理、GPU 计算和 checkpoint I/O）及 P2R 发送。
  - `T_supply = global batch × T_episode ÷ S`，其中 `T_episode` 包含逐 tick 的渲染、推理、排队时间，以及 episode 启动和权重同步停顿。
  - `S` 是全机群的并发槽位数，等于 rollout cell 数乘以每个 cell 的并发上限。

#### 实验记录与分析工具

- **系统效率**同时记录 `consumed_steps_per_gpu_hour` 和 `consumed_rollouts_per_gpu_hour`，分别衡量有效 step 和 episode 的消费效率。
- **一级指标**记录 `G`、`T_iter` 和 `K`。联合查看有效 step 的生成速率（`perf/throughput/valid_rollout_steps_per_s`）与消费速率（`perf/throughput/consumed_valid_steps_per_s`），以及跳过、重试和过期的 rollout（`alpagym_payload_skips`、`alpagym_rollout_freshness`）。
- **二级指标**拆开测量 trainer 的数据准备、整理、GPU 计算、checkpoint I/O 和 P2R 发送，以及 rollout 的 episode 耗时和并发槽位数。

表 5-4 列出采集和分析这些指标的工具。

**表 5-4 效率分析工具**

| 工具 | 用途 | 特点 |
| --- | --- | --- |
| Prometheus | 采集吞吐、队列深度、阶段耗时、权重同步及 GPU 利用率（经 DCGM exporter） | 常开，数据在运行目录的 `prometheus/data` |
| `alpagym-perf` | 回读已完成运行的 Prometheus 数据，分析瓶颈和阶段耗时 | 事后分析 |
| Nsight Systems | 通过对齐 AlpaGym 和 AlpaSim 的 NVTX 区间定位 GPU 争用和跨进程等待 | 按需采集指定窗口，采集本身有开销 |

### 5.2.2 瓶颈判断方法

可从 `trainer/step` 估算 `T_trainer`。本文稳态 P2R 约为 1 秒，初步判断瓶颈时可忽略。用 `T_episode` 和并发槽位数估算 `T_supply`。当 trainer 侧饱和时，Controller 的派发上限会压低 rollout 的实测吞吐，因此要同时检查下列三项指标（表 5-5）。

- `perf/trainer/waiting_fraction` 衡量 trainer 等待 rollout 数据的时间占比。
- `perf/topology/inflight_fraction` 衡量已派发且未被训练消费的 rollout 占派发上限的比例。此拓扑的派发上限按 `(ceil(rollout cell 数 × 每次领取的批大小 × n_generation ÷ global batch) + 2) × global batch` 计算。达到上限时 Controller 暂停派发。
- `perf/topology/rollout_slot_utilization` 用窗口内正在执行的 rollout 平均数除以全机群最大并发数。

配比可调到略偏 rollout-bound，使 trainer 每步只短暂等数据，且已完成的 rollout 少有积压。Trainer-bound 时，在途数可能达到派发上限，仿真器空转，已完成的 rollout 也可能在缓冲区逐渐变旧。用实测 `T_trainer` 与计算出的 `T_supply` 交叉核对判断。

**表 5-5 Rollout 受限与 trainer 受限的指标判读**

| 指标 | rollout-bound | trainer-bound |
| --- | --- | --- |
| `perf/trainer/waiting_fraction`（trainer 等数据占比） | 明显大于 0 | 接近 0 |
| `perf/topology/inflight_fraction`（在途占比） | 远低于 1 | 接近 1 |
| `perf/topology/rollout_slot_utilization`（并发槽位占用） | 接近 1 | 低于 1 |
| 耗时交叉验证 | `T_supply > T_trainer` | `T_supply < T_trainer` |
| 后续排查 | `T_supply` 的各项耗时 | `T_trainer` 的各项耗时 |

### 5.2.3 GPU 平衡配比公式

平衡点满足 `T_supply = T_trainer`。将 global batch 表示为每个 policy trainer 的 rollout 数乘以 trainer 数，可得到以下估算式。

`rollout cell 数 ÷ policy trainer 数 = 每个 trainer 每次迭代消费的 rollout 数 × T_episode ÷（每个 cell 的并发槽位数 × T_trainer）`

- 使用实测的 `T_episode` 和 `T_trainer`。优化改变这两个时间后，用新的测量值重新估算配比。
- 也可用一次略偏 rollout-bound 的运行交叉验证。取同一窗口，按 `已消费 rollout 数 ÷ 窗口时长 ÷ cell 数` 估算单 cell 供给速率，按 `已消费 rollout 数 ÷ 窗口时长 ÷（1 − trainer 等数据占比）÷ trainer 数` 估算单 trainer 消费能力。平衡点满足两侧的总速率相等。每个 trainer 消费的样本数变化时，重新测量。
- 每个 policy trainer 每次迭代的 rollout 数用实际 global batch 除以 trainer 数。按整数配置每个 trainer 的样本数时，global batch 可能随配比变化。2B 实验的 7 + 9 对应 49 条，5 + 11 对应 50 条。

## 5.3 流水线优化实验

本节介绍 rollout、policy trainer 和通信环节的流水线优化，并逐项验证其收益。[第 5.4 节](#54-gpu-配比平衡实验)根据优化后的实测速率估算 GPU 配比，再通过实验找出系统吞吐最高的配比。

### 5.3.1 优化项

以下结果来自 H20 实验。不同模型和运行规模使用各自的测试配置。项目说明见 [AlpaGym 仓库](https://github.com/NVlabs/alpagym)。

#### 通信优化

- 启用 `NCCL_NET=IB`。两节点点对点带宽约从 3.1 提升到 38.6 GB/s（约 12 倍）。10B 快速验证中，权重同步约从 15 s 缩短到 1 s。2B 的端到端结果见表 5-8。
- R2P 通过 NCCL 传输。在双 GPU 的 10B 快速验证中，用 NCCL 替换磁盘传输后，端到端加速为 2.38 倍。
- 跳过最后一次 P2R。双 GPU 的 10B 快速验证中，省去的一次同步耗时为 30.012 s。

#### Rollout 侧优化

- 关闭视频输出（`render_video=false`）。双 GPU 的 10B 快速验证中，每个 episode 节省约 31 s。
- 开启批预取（`prefetch_rollout=true`，需 `dp_shard_size=1`）。Worker 在当前批运行时提前领取下一批，减少整批返回前的槽位空闲。在 rollout 受限的 2B 配比 8 + 8 中，关闭预取使有效 step 消费效率从 617 降至 549，下降约 11%（表 5-7）。

#### Policy trainer 侧优化

- 在 Cosmos-RL 的 GRPO 训练中预取 mini-batch。双 GPU 的 10B 快速验证中，运行耗时下降约 3%。

### 5.3.2 实验验证

**表 5-6 流水线优化验证实验设计**

| 实验 | 改动 | 配比 | 指标 |
| --- | --- | --- | --- |
| A | 关闭批预取（`cosmos.rollout.prefetch_rollout=false`）。`max_inflight_steps` 固定为开启预取时的值 4 | 8 + 8 | 槽位占用、在途占比、`consumed_steps_per_gpu_hour` |
| B | 对比 `NCCL_NET=IB` 和 NCCL 默认网络。另用两节点各一张卡执行 1 GiB 的 NCCL send/recv 带宽测试 | 6 + 10 | P2R、R2R、`T_trainer`、实测网络与跨节点带宽 |

选择配置时，让被优化的一侧位于关键路径。批预取在 rollout 受限的配比上度量端到端收益，权重同步优化在 trainer 受限的配比上测量。每项实验同时记录相关阶段耗时和整体效率。

#### 实验 A · 批预取

**表 5-7 实验 A（8 + 8）批预取结果**

| 指标 | 开预取（第 1 次） | 开预取（第 2 次） | 关预取 |
| --- | --- | --- | --- |
| `consumed_steps_per_gpu_hour` | 634 | 600 | 549 |
| `consumed_rollouts_per_gpu_hour` | 18.7 | 18.3 | 17.4 |
| `T_iter`（s） | 578 | 589 | 621 |
| trainer 等数据占比 | 23% | 28% | 33% |
| 槽位占用（整次运行） | 94% | 94% | 86% |
| 在途数均值占上限的比例（上限 192） | 72% | 72% | 41% |
| GPU 利用率（rollout cell / policy trainer） | 87% / 73% | 86% / 69% | 77% / 63% |

原稿将槽位占用标为整次运行，其余指标列在稳态结果中。该行的计算口径需用实验日志复核。

- **Rollout 受限时**，关闭预取后，`consumed_steps_per_gpu_hour` 从 617（两次开启预取的均值）降到 549，下降约 11%。`consumed_rollouts_per_gpu_hour` 下降约 6%，迭代周期增加约 6%。
- **Trainer 受限时**，在另一组 6 + 10 的测试里，关闭预取而未固定派发上限会使上限由 240 降至 144。达到上限后 Controller 暂停派发，3 个 rollout worker 因取不到场景退出，作业失败。比较预取开关时应控制派发上限。

#### 实验 B · NCCL 网络选择

**表 5-8 实验 B（6 + 10）2B 模型训练与独立带宽测试结果**

| 指标 | 启用 IB（`NET/IB/0~5GDRDMA`） | 默认网络（Libfabric） |
| --- | --- | --- |
| 跨节点带宽（GB/s，独立测试） | 38.63 | 3.14 |
| `T_trainer`（s） | 630 / 660 / 668 | 672 |
| P2R 均值 (s) | 1.42 / 2.02 / 1.40 | 0.70 |
| R2R 均值 (s) | 2.34 / 2.41 / 1.69 | 2.55 |
| `consumed_steps_per_gpu_hour` | 527 / 541 / 536 | 543 |

独立带宽测试中，IB 约为 38.6 GB/s，默认 Libfabric 约为 3.1 GB/s，相差约 12 倍。表 5-8 的 2B 训练测试中，与默认网络的单次结果相比，启用 IB 的各次运行均出现更长的 P2R 平均耗时和更低的有效 step 消费效率。

2B 每次约同步 379 MiB，按独立带宽测试估算，纯传输时间只相差约 0.1 s。10B 每次约同步 20 GB，快速验证中权重同步约从 15 s 缩短到 1 s。

按目标模型和集群网络分别检查权重同步耗时和端到端效率，再评估 `NCCL_NET=IB` 的收益。

## 5.4 GPU 配比平衡实验

### 5.4.1 实验思路

以下实验用 `consumed_steps_per_gpu_hour` 比较端到端效率。各组按对应配方采用第 5.3 节的部分优化，包括 `render_video=false` 和 `NCCL_NET=IB`；批预取按实验组分别设置，10B 四节点实验关闭预取。

1. **实验 A（2B，两节点）**。在 16 张 GPU 上测量 6 + 10 基线，记录效率、瓶颈指标、`T_episode` 和 `T_trainer`。按第 5.2.3 节预测平衡点，再实测相邻的 GPU 配比。
2. **实验 B（2B，四节点）**。保持每个 trainer 的样本数及每个 cell 的并发设置，扩展到 32 张 GPU，验证两节点附近的平衡趋势和每 GPU 小时效率是否保持。先测试 12 + 20、14 + 18、16 + 16，再保留两节点基线预测的连续比率，推算四节点的候选配比并补测。
3. **实验 C（10B，两节点）**。固定使用 16 张 GPU，以 4 + 12 为基线，预测并实测相邻配比。A 和 C 的工作负载不同，分别比较各自相对基线的变化。
4. **实验 D（10B，四节点）**。沿用实验 C 的数据和训练配方，扩展到 32 张 GPU。比较由两节点实测配比等比扩展得到的配置与连续比率选出的相邻配置，并检查每 GPU 小时效率的变化。结果见表 5-14。

所有 GPU 配比均按 **policy trainer + rollout cell** 书写。表 5-9 列出四组实验的配置。

**表 5-9 GPU 配比平衡实验配置**

| 配置项 | 实验 A（2B，两节点） | 实验 B（2B，四节点） | 实验 C（10B，两节点） | 实验 D（10B，四节点） |
| --- | --- | --- | --- | --- |
| 目的 | 测基线、预测平衡配比、扫描周围配比 | 放大后最佳配比是否仍成立 | 换模型后预测是否仍成立 | 验证四节点的配比预测和每 GPU 小时效率 |
| 模型与资源 | Alpamayo 2 Edge（Edge CR3、CSD v2.0 配方），2 节点 16 张 H20 | Alpamayo 2 Edge，扩至 4 节点 32 张 H20 | Alpamayo 1.5 10B，2 节点 16 张 H20 | Alpamayo 1.5 10B，扩至 4 节点 32 张 H20 |
| GPU 配比 | 6 + 10（基线）、5 + 11、7 + 9、8 + 8 | 12 + 20、14 + 18、16 + 16；另补测 13 + 19、15 + 17 | 4 + 12（基线）、5 + 11、6 + 10、8 + 8 | 9 + 23、10 + 22、11 + 21、12 + 20（见表 5-14） |
| Global batch | 按表中配比分别为 48、50、49、48，每 trainer 为 8、10、7、6（`n_generation=1`） | 12 + 20、14 + 18、16 + 16 分别为 96、98、96；每 trainer 为 8、7、6，`n_generation=1`。13 + 19、15 + 17 分别为 91、90 | 通常为 48（16 个场景 × 3）。5 + 11 时为 45。每 trainer 分别为 12、9、8、6 | 分别为 81、90、99、108，每 trainer 为 9（`n_generation=3`） |
| 场景与迭代数 | 20 个场景，10 次迭代 | 同一组 20 个场景，10 次迭代；场景池遍历 50 次，提供 1,000 条 rollout | `perf_baseline` 的 125 个场景，15 次迭代 | 与实验 C 相同的 125 个场景，15 次迭代 |

实验 A、B 的 `n_generation=1` 用于系统性能测量，组内 advantage 的训练条件见第 5.1.3 节。以下结果验证运行流程和效率，不用于证明策略收敛或驾驶质量提升。实验 B 每个 cell 并发为 4，开启批预取和 `NCCL_NET=IB`，关闭 MPS。对应配比从两节点扩到四节点时，GPU 数与 global batch 同时翻倍，属于弱扩展式比较。

### 5.4.2 实验验证

#### 基线与平衡预测

用两节点基线的实测耗时，按第 5.2.3 节估算 `k = rollout cell 数 / trainer 数`，得到 trainer 占全部 GPU 的连续比率 `r = 1 / (1 + k)`。扩展到 `N` 张 GPU 时，保留 `r` 并计算 `N × r`，再向下和向上取整作为实测候选。该估算假设 trainer 耗时随每卡样本数近似线性变化，且单 cell 的供给能力保持。

**表 5-10 基线实验结果与平衡配比预测**

| 指标 | 2B 基线（6 + 10） | 10B 基线（4 + 12） |
| --- | --- | --- |
| `consumed_steps_per_gpu_hour`（每 GPU 小时消费的有效 step 数） | 约 534（527 / 541） | 约 1,055 |
| `consumed_rollouts_per_gpu_hour`（每 GPU 小时消费的 rollout 数） | 约 14.8（15.0 / 14.5） | 约 27.6 |
| `T_iter`（迭代周期） | 约 640 秒 | 约 364 秒 |
| `T_trainer`（trainer/step） | 约 645 秒 | 约 369 秒 |
| `T_episode`（rollout/episode） | 约 392 秒 | 约 244 秒 |
| `T_supply`（计算值，global batch × T_episode ÷ 并发槽位数） | 约 470 秒 | 约 244 秒 |
| `perf/trainer/waiting_fraction`（trainer 等数据占比） | 约 0% | 约 0% |
| `perf/topology/rollout_slot_utilization`（并发槽位占用） | 约 68%（整段运行） | 约 54% |
| `perf/topology/inflight_fraction`（在途占比） | 约 85%（整段运行） | 约 91% |
| GPU 利用率（rollout cell / policy trainer） | 约 52% / 98% | 约 33% / 93% |
| **瓶颈判断** | **trainer-bound** | **trainer-bound** |
| **预测的连续比率 `r`（trainer GPU / 总 GPU，每 cell 并发为 4）** | **`r ≈ 0.4513`**。例如，16 张 GPU 对应 7.22 个 trainer，取 **7 + 9**。32 张 GPU 对应 14.44 个 trainer，取 **14 + 18**。 | **`r ≈ 0.3351`**。例如，16 张 GPU 对应 5.36 个 trainer，取 **5 + 11**。32 张 GPU 对应 10.72 个 trainer，取 **11 + 21**。 |

#### 实验 A · 2B 模型的两节点 GPU 配比验证

用 6 + 10 基线的 `T_trainer ≈ 645.188 s` 和 `T_episode ≈ 392.248 s`，以及每 trainer 8 条 rollout、每 cell 4 个并发槽位，得到 `k ≈ 1.216`、`r ≈ 0.4513`。16 张 GPU 对应 7.22 个 trainer，邻近配比为 7 + 9 和 8 + 8。

**表 5-11 2B Alpamayo 2 Edge 的 GPU 配比验证（两节点 H20）**

| GPU 配比 | 有效 step / GPU 小时 | Rollout / GPU 小时 |
| --- | --- | --- |
| 5 + 11 | 450（基线的 0.84 倍，预测 0.83 倍） | 12.1（0.82 倍） |
| 6 + 10（基线） | 534 | 14.8 |
| 7 + 9 | **712**（1.33 倍，预测 1.17 倍） | **19.6**（1.32 倍） |
| 8 + 8 | 617（1.16 倍，预测 1.10 倍） | 18.5（1.25 倍） |

- **7 + 9 在所测配比中效率最高**，与预测的 7.22 个 trainer 一致。相对 6 + 10 基线，rollout 消费效率提高约 32%，有效 step 消费效率提高约 33%。相对 8 + 8，两项分别高约 6% 和 15%。Rollout 口径的差距略高于重复实验的波动（约 1% 至 3.5%）。控制器日志显示两者迭代周期只差约 5%，perf 指标约差 17%。解读差异时需注明测量来源。
- **瓶颈在 7 + 9 与 8 + 8 之间切换**。按 5 + 11、6 + 10、7 + 9、8 + 8 的顺序，trainer 等待数据占比分别是 0%、0%、0.5%、25.5%。7 + 9 接近平衡，5 + 11 的 rollout cell GPU 利用率约为 24%。

#### 实验 B · 2B 模型从两节点到四节点的扩展验证

将实验 A 从基线得到的 `r ≈ 0.4513` 用于 32 张 GPU，预测约 14.44 个 trainer，邻近候选为 14 + 18 和 15 + 17。14 + 18 也对应两节点 7 + 9 直接翻倍，15 + 17 是保留连续比率后选出的候选。

**表 5-12 2B Alpamayo 2 Edge 的四节点配比验证（H20）**

| GPU 配比 | 有效 step / GPU 小时 | Rollout / GPU 小时 |
| --- | --- | --- |
| 12 + 20 | 537.5 | 14.45 |
| 13 + 19 | 652 | 17.7 |
| **14 + 18（由两节点 7 + 9 等比扩展）** | **706** | **19.6** |
| 15 + 17 | 639 | 18.5 |
| 16 + 16 | 617 | 18.15 |

- **四节点结果与实验 A 的配比趋势一致**。实验 A 中 7 + 9 的效率最高，扩展到四节点后，对应的 14 + 18 在已测配比中效率最高，也接近连续比率预测的 14.44 个 trainer。相对 12 + 20，有效 step 和 rollout 消费效率分别约高 31% 和 36%；相对 16 + 16，分别约高 14% 和 8%。这一结果支持实验 A 中通过平衡训练与 rollout 资源提高系统效率的思路，具体收益范围仍需重复实验确认。
- **瓶颈切换趋势也与实验 A 一致**。12 + 20 与两节点的 6 + 10 一样，主要受训练侧限制，trainer 等数据占比为 0%；16 + 16 与 8 + 8 一样，转为 rollout 侧供给受限，trainer 等数据占比约为 26%。14 + 18 仍略偏训练侧，等待占比为 0%。到 15 + 17 时，等待占比升至 16%，rollout 供给开始限制吞吐。
- **两节点到四节点接近线性扩展**。以 7 + 9 → 14 + 18 为例，GPU 数和 global batch 同时翻倍，每 GPU 小时有效 step 消费量从 712 变为 706，基本保持，总吞吐约为原来的 1.98 倍。这说明该工作负载在两节点到四节点之间具有较好的可扩展性。

#### 实验 C · 10B 模型的两节点 GPU 配比验证

用 4 + 12 基线的 `T_trainer ≈ 369 s` 和 `T_episode ≈ 244 s`，以及每 trainer 12 条 rollout、每 cell 4 个并发槽位，得到 `k ≈ 1.984`、`r ≈ 0.3351`。16 张 GPU 对应 5.36 个 trainer，邻近配比为 5 + 11 和 6 + 10。

**表 5-13 10B Alpamayo 1.5 的 GPU 配比验证（两节点 H20）**

| GPU 配比 | 有效 step / GPU 小时 | Rollout / GPU 小时 |
| --- | --- | --- |
| 4 + 12（基线） | 1,055 | 27.6 |
| 5 + 11 | **1,385**（1.31 倍，预测约 1,310） | **32.8**（1.19 倍） |
| 6 + 10 | 1,330（1.26 倍，预测约 1,270） | 32.7（1.18 倍） |
| 8 + 8 | 1,070（1.01 倍，预测约 1,020） | 25.3（0.92 倍） |

- **5 + 11 和 6 + 10 的 rollout 消费效率接近**（32.8 对 32.7），与预测的 5.36 个 trainer 一致。5 + 11 的有效 step 消费效率为所测配比中最高，相对 4 + 12 基线约高 31%，rollout 消费效率约高 19%。
- **瓶颈在 5 + 11 与 6 + 10 之间切换**。按 4 + 12、5 + 11、6 + 10、8 + 8 的顺序，trainer 等待数据占比分别是 0%、1%、22%、55%。

#### 实验 D · 10B 模型从两节点到四节点的扩展验证

将实验 C 的基线比率 `r ≈ 0.3351` 用于 32 张 GPU，预测约 10.72 个 trainer，邻近候选为 10 + 22 和 11 + 21。10 + 22 也对应两节点 5 + 11 直接翻倍。另测 9 + 23 和 12 + 20，覆盖 trainer 更少和更多的配比。

四节点沿用 10B 的数据和训练配方：125 个场景、GRPO、`replay_optimization_iterations=1`、`n_generation=3`、每 cell 并发为 4，关闭批预取。四组每 trainer 均为 9 条 rollout，global batch 分别为 81、90、99、108。各完成 15 次训练迭代，指标统一取原始 `alpagym-perf` 最后 65% 窗口，按全部 32 张 H20 计算。

**表 5-14 10B Alpamayo 1.5 的四节点配比验证（H20）**

| GPU 配比 | 有效 step / GPU 小时 | Rollout / GPU 小时 |
| --- | --- | --- |
| 9 + 23 | 1,170 | 27.5 |
| **10 + 22** | **1,250** | **29.6** |
| 11 + 21 | 1,200 | 28.2 |
| 12 + 20 | 1,200 | 28.4 |

- **10 + 22 在已测四组中吞吐最高。** 9 + 23 的有效 step 和 rollout 消费效率分别比 10 + 22 低约 6.4% 和 7.1%。11 + 21 和 12 + 20 的有效 step 消费效率也低于 10 + 22。
- **9 + 23 和 10 + 22 均受训练侧限制。** 两组 trainer 等数据占比均为 0%。增加到 11 或 12 个 trainer 后，等待占比分别升至 9% 和 20%，rollout 供给约束增强。
- **两节点到四节点的每 GPU 效率有所下降。** 5 + 11 → 10 + 22 保持每 trainer 9 条 rollout，GPU 数与 global batch 同时翻倍；有效 step / GPU 小时从 1,385 变为 1,250，约保留 90%。连续比率可用于筛选邻近候选，扩展后的效率和最佳整数配比仍需实测确认。

#### 实验小结

四组实验以两节点基线实测的 trainer 和 rollout 耗时为输入，计算 trainer GPU 占总 GPU 的连续比率，并在两节点和四节点分别验证配比预测。

**实验 A 和 C 验证了同一规模下的配比预测。** 在与基线相同的 16 张 GPU 上，2B 和 10B 的预测分别是 7.22 和 5.36 个 trainer。对应的整数配比 7 + 9 和 5 + 11 分别在各自的实测配置中吞吐最高。

**实验 B 和 D 验证了两节点的预测比率可用于四节点选点。** 将同一个比率用于 32 张 GPU，2B 和 10B 分别预测需要 14.44 和 10.72 个 trainer。实测吞吐最高的 14 + 18 和 10 + 22 都落在各自预测点的相邻整数配比内。这表明两节点基线可用于缩小四节点的配比搜索范围，预测点上下相邻的配比仍需用实测吞吐比较。

##### 进一步优化

- **用系统吞吐选配比，用 GPU 利用率和等待时间找瓶颈。** 实验 D 中，9 + 23 的 trainer GPU 利用率更高，但 10 + 22 的吞吐最高，且 trainer 没有等数据。因此，可从 10 + 22 出发，先分析训练侧耗时。
- **任一侧提速后，再重新平衡 GPU 配比。** 如果 trainer 提速后开始等数据，可以试着多分 GPU 给 rollout。如果 rollout 提速后更少的 GPU 就能维持供给，可以把腾出的 GPU 分给 trainer。优化后重测两侧耗时、重算连续比率，再比较原配比和新候选的实测吞吐。

![实验 A–D 的 trainer 与 rollout GPU 利用率及归一化吞吐](assets/alpagym_gpu_utilization_abcd.png)

**图 5-5 实验 A–D 的 GPU 利用率和归一化吞吐。** 左轴是各角色的平均 GPU 利用率，右轴是每 GPU 小时消费的有效 step 数，按各实验的最高值归一化为 1。各点取对应运行的最后 65% 窗口，有重复运行时取均值。
