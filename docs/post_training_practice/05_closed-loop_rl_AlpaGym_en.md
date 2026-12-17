# 05. Closed-Loop Reinforcement Learning with AlpaGym

## 5.1 System Architecture and Closed-Loop Training Workflow

In closed-loop reinforcement learning (RL), the policy generates training samples by running episodes in a simulator. AlpaGym coordinates sensor rendering in reconstructed scenes, online inference with the current policy, and policy updates across multiple GPUs and nodes. This chapter explains how these stages work together, how to locate bottlenecks, and how to validate performance improvements.

### 5.1.1 System Overview

AlpaGym separates the control plane from the execution plane.

- **Control plane (host).** Handles configuration, launch, and monitoring. It includes the CLI, Hydra configuration, AlpaSim checkout management, Slurm job submission and lifecycle management, and Prometheus telemetry. On Slurm clusters, the login node submits the job and the allocated nodes run it.
- **Execution plane (GPU containers).** Three components run simulation and training together. Figure 5-1 shows how they communicate.
  - **Cosmos-RL** schedules the outer RL loop, including rollouts, training, and weight synchronization. Its components include a Redis-backed controller, policy trainers that run GRPO updates, and rollout workers that run policy inference.
  - **AlpaSim** advances each episode. Its Wizard starts services including the NRE renderer, physics, and runtime.
  - **AlpaGym** implements the Cosmos-RL rollout and policy workers and connects Cosmos-RL with AlpaSim.

![AlpaGym execution-plane components and communication protocols](assets/alpagym_execution_architecture.png)

**Figure 5-1. AlpaGym execution-plane components and communication protocols.** AlpaSim and rollout workers exchange sensor data and driving actions over gRPC. NCCL carries episode data and model weights. The Cosmos-RL controller coordinates rollout and training through Redis.

A **rollout cell** is the deployment unit on the rollout side. One rollout worker, an NRE renderer, and a physics service share a GPU. AlpaSim Wizard manages the simulation services in the cell (Table 5-1). Because inference and rendering share a GPU, the cell is the unit of analysis for concurrency and resource contention.

**Table 5-1. Rollout cell components**

| Component | Provided by | Role |
| --- | --- | --- |
| Rollout worker | Cosmos-RL defines the role, and AlpaGym implements it | Runs policy inference and exposes a gRPC service for AlpaSim |
| NRE renderer | AlpaSim | Renders scenes using 3D Gaussian Splatting (3DGS) |
| Physics service | AlpaSim | Advances ego-vehicle dynamics |
| Wizard | AlpaSim launcher, started by the host for each cell | Starts and manages the renderer, physics service, runtime, and other AlpaSim services |

Each rollout cell has one rollout worker. The worker is the process that fetches tasks and runs inference. The cell is the deployment unit used for GPU allocation and contention analysis.

The components communicate as follows.

- AlpaSim and the rollout worker use bidirectional gRPC. The worker's `EgodriverServer` receives sensor data from AlpaSim at each simulation tick and returns the driving action produced by the policy.
- Episode payloads travel from the rollout worker to the policy trainer over NCCL. Model weights travel in the opposite direction.
- The Orchestrator in Figure 5-1 is the Cosmos-RL controller. It coordinates rollout workers and trainers through a custom protocol over Redis.

### 5.1.2 Startup and Control Flow

Startup runs once per job. Figure 5-2 shows a two-node Slurm run with 16 GPUs, assigning 4 GPUs to policy trainers and 12 to rollout cells.

![Startup and control-flow sequence for a two-node Slurm job](assets/alpagym_startup_sequence.png)

**Figure 5-2. Startup and control flow.** AlpaSim services and Cosmos-RL start in parallel. The components then establish gRPC and NCCL communication and complete the initial weight synchronization.

1. **Prepare and submit the job.** Hydra composes the configuration on the login node and saves it in the run directory. The host then generates and submits an `sbatch` job. Local runs skip this step.
2. **Resolve the AlpaSim checkout.** After the job starts, the host locates and caches the AlpaSim code.
3. **Allocate GPUs and prepare images.** The host assigns GPUs to policy trainers and rollout cells based on the allocated hosts and the number of GPUs per node, then imports the container images. Figure 5-3 shows the allocation.
4. **Start telemetry.** The host starts Prometheus. The job stops if telemetry cannot start.
5. **Start AlpaSim Wizard.** The host starts one Wizard per rollout cell, for a total of 12 in this example. Each Wizard starts the cell's NRE renderer, physics, runtime, and other service containers.
6. **Start Cosmos-RL.** The controller, policy trainers, and rollout workers start. In parallel, a host background thread waits for each Wizard to become ready and writes the runtime addresses to a file registry in the run directory. Workers wait for the topology to become ready before loading scenes.
7. **Connect to AlpaSim.** Each rollout worker waits for the registry to mark the topology ready, reads its local cell's AlpaSim runtime address, and starts its gRPC driver. The worker includes the driver address in each `simulate` request so AlpaSim can call it back.
8. **Synchronize initial weights.** The controller writes the NCCL rendezvous address to the registry. Policy trainers and rollout workers use it to establish communication. The first policy-to-rollout (P2R) synchronization transfers the initial weights before workers begin generating rollouts.

As the job approaches its time limit, Slurm sends `SIGUSR1`. The job lifecycle manager cleans up and requeues the job, which resumes from the latest checkpoint.

**GPU allocation.** Figure 5-3 shows the 2B deployment. Node 0 runs 4 policy trainers and 4 rollout cells. Node 1 runs 8 rollout cells.

In Cosmos-RL's disaggregated mode, each policy trainer has a dedicated GPU. Within each rollout cell, the rollout worker, NRE renderer, and physics service share a GPU.

When the model or workload changes, recalculate the allocation using [Section 5.2.3](#523-estimating-a-balanced-gpu-allocation).

![GPU allocation for a 2B model across two nodes and 16 GPUs](assets/alpagym_gpu_allocation.png)

**Figure 5-3. Two-node, 16-GPU deployment for a 2B model.** Node 0 runs 4 policy trainers and 4 rollout cells. Node 1 runs 8 rollout cells. Each block represents one GPU.

### 5.1.3 Closed-Loop RL Training Workflow

After startup, the system enters the training loop. In the two-node deployment in Figure 5-3, 12 rollout cells generate episodes concurrently. Four policy trainers consume those episodes, update the policy, and synchronize the updated weights back to the rollout cells.

The steps below follow the numbering in Figure 5-4.

![Closed-loop RL training workflow showing the inner simulation loop and the outer training loop](assets/alpagym_closed_loop_training_flow.png)

**Figure 5-4. Closed-loop RL training workflow.** Cosmos-RL schedules the outer loop, which covers scene dispatch, scoring, training, and weight synchronization. Within each rollout cell, the inner loop runs policy inference and advances the environment at each tick.

**Fetch and dispatch scenes (①, ②)**

A rollout worker fetches `cosmos.rollout.batch_size` scenes (payloads) from Cosmos-RL at a time. Each scene expands into `n_generation` sibling episodes with different random seeds. The same worker executes all siblings in the same cell. Different scenes can go to different workers.

A batch contains `batch_size × n_generation` episodes. The worker returns the batch once all its episodes finish. With `prefetch_rollout` enabled, the worker can fetch up to two batches ahead. Actual concurrency is the smaller of the number of pending episodes and `max_concurrent_simulate_calls_per_worker`. The example topology uses a concurrency limit of 4.

**Run closed-loop simulation at each tick (③, ④)**

The inner loop advances one driving tick at a time. After the policy takes control, each tick runs one policy inference and advances the simulation once. The example configuration uses a 0.2 s control period and allows up to 30 ticks per episode. The ground-truth trajectory drives the first 8 ticks (1.6 s) for warmup. The policy then controls up to 22 ticks.

1. The NRE renderer renders camera images from the current ego-vehicle pose. The default is 4 cameras at 1080p.
2. AlpaSim sends the camera images, ego-vehicle state, and navigation information over gRPC to the rollout worker's `EgodriverServer`.
3. The inference engine batches requests from concurrent episodes into one forward pass and returns the predicted trajectories.
4. AlpaSim advances the ego vehicle along the predicted trajectory and starts the next tick.

The observation at the next tick depends on the current action, so ticks within an episode run sequentially. Running several episodes concurrently on the same GPU can improve utilization. Staggering episode starts with a start gate can reduce contention between rendering and inference on the shared GPU.

**Score episodes (⑤)**

The rollout worker computes rewards locally. After Cosmos-RL filters the outputs, the reward travels to the policy trainer with `EpisodeOutput`. Table 5-2 lists the terms and weights in the `progress_safety` reward.

`reward = progress − 10 × collision_any − 5 × offroad − 0.01 × distance_to_gt`

**Table 5-2. Reward terms and weights for `progress_safety`**

| Term | Definition | Weight |
| --- | --- | --- |
| `progress` | Fraction of the ground-truth route completed (0 to 1), evaluated at the end of the episode | +1.0 |
| `collision_any` | 1 if any front, rear, or side collision occurs | −10.0 |
| `offroad` | 1 if the vehicle touches or crosses the road boundary | −5.0 |
| `distance_to_gt` | XY root mean square error relative to the ground-truth trajectory in the ego-vehicle coordinate frame | −0.01 |

The valid window starts when the policy takes control (`eval_relevant > 0`) and ends at the first collision, road departure, or deviation of at least 4.0 m from the ground-truth trajectory. Steps outside this window are marked invalid (`step_valid = 0`) and contribute no gradient.

After all `n_generation` episodes for a scene have been scored, Cosmos-RL computes the group-relative advantage and enqueues each rollout with its advantage in the controller's buffer.

**Train the policy (⑥)**

The Cosmos-RL controller schedules training, and the policy trainers execute it.

1. **Trigger an iteration.** When the controller has `train_batch_per_replica × number of policy trainers` rollouts in its buffer, it dequeues a global batch in first-in, first-out order and distributes it to the trainers. Rollouts from one scene can go to different trainers.
2. **Assemble samples.** Each trainer expands its rollouts into per-step samples. Valid steps in an episode share the episode's group-relative advantage. Invalid steps receive zero advantage and contribute no gradient. A group needs at least two rollouts (`n_generation > 1`) to produce a nonzero group-relative advantage.
3. **Replay and update.** Trainers divide the trajectories into mini-batches, run forward passes with the current weights, and compute and backpropagate the per-step loss for the selected objective. They synchronize gradients before updating parameters.
4. **Synchronize weights.** Once the update finishes, the system proceeds to step ⑦ in Figure 5-4.

One training iteration consumes one global batch. An epoch covers the full scene set.

The default trainer is `alpagym_grpo`. Table 5-3 lists the configurable training options.

**Table 5-3. Configurable training options**

| Configuration | Option | Description |
| --- | --- | --- |
| Objective (`replay_objective`) | `grpo` (default) | PPO-style ratio clipping with ε = 0.2 and `kl_beta=0` by default |
| Objective (`replay_objective`) | `sapo` | Smoothly attenuates the ratio. Requires the `alpagym_grpo` trainer and has a preset at `experiment/sapo` |
| Group-relative advantage (`algo`) | `grpo` (default) | Centers advantages around the group mean. Dr. GRPO (`unbiased_advantage`) is enabled by default and omits division by the group standard deviation |
| Group-relative advantage (`algo`) | Self-registered algorithm | Policy packages can register algorithms at import time |
| Joint supervised training (`supervised`) | Optional | Adds an open-loop SFT objective alongside the RL objective. The policy package must implement the objective |
| Trainer (`trainer_type`) | `alpagym_grpo` (default) | Supports stateless trajectory policies. Policy packages can also provide a custom trainer |

**Synchronize weights (⑦)**

After the update, a policy trainer sends the new weights to one rollout worker (P2R). That worker broadcasts the weights to the other rollout workers (R2R). Rollout-to-policy (R2P) carries training data. P2R and R2R carry weights. The three paths use separate NCCL communicators.

Rollout cells continue using the previous weights while the trainers update the policy. When new weights arrive, the inference engine pauses briefly to install them. In one 2B experiment, the pause averaged about 0.2 s. Active episodes wait and then continue. Trainers can therefore consume data generated by older policy versions, and the policy version can change within an episode.

## 5.2 Performance Analysis

Estimate the cost of reaching a target checkpoint from the number of training iterations required and the GPU-hours per iteration.

`Training cost (GPU-hours) ≈ iterations to target × mean GPU-hours per iteration`

### 5.2.1 Performance Metrics

GPU-hours per iteration equal the number of allocated GPUs multiplied by the iteration duration in hours. Normalizing by the number of valid steps consumed during training gives `consumed_steps_per_gpu_hour`, the number of valid simulation steps consumed per allocated GPU-hour.

#### System Efficiency Metric

`consumed_steps_per_gpu_hour = valid steps consumed in the window × 3600 ÷ (window duration in seconds × allocated GPUs)`

- **Valid step count.** Sum the increases in `alpagym_trainer_consumed_steps` across all policy trainers during the measurement window. Count real simulation steps in the valid window and exclude padding.
- **Measurement window.** Use either the entire run or a steady-state interval. The entire run includes startup and shutdown. Record which window each result uses.
- **GPU count.** Count all GPUs allocated to the job, including policy trainers, rollout cells, and idle GPUs.

#### Components of System Efficiency

Let `K` be the number of valid steps consumed per iteration, `G` be the number of GPUs, and `T_iter` be the iteration duration in seconds.

`consumed_steps_per_gpu_hour = K ÷ (G × T_iter ÷ 3600)`

- `K` is approximately the global batch size multiplied by the mean number of valid steps per rollout. Early termination shortens rollouts. Skips, expiration, and filtering also affect how much data is available to train on.
- In the topology described here, each trainer or cell uses one GPU. `G` is the number of policy trainers and rollout cells, plus any idle GPUs.
- `T_iter ≈ max(T_trainer, T_supply)`. When both sides run concurrently, the slower side determines the iteration duration.
  - `T_trainer` includes `trainer/step` (data preparation, collation, GPU computation, and checkpoint I/O) plus the P2R send.
  - `T_supply = global batch × T_episode ÷ S`. `T_episode` includes per-tick rendering, inference, and queueing, as well as episode startup and weight synchronization pauses.
  - `S` is the number of concurrent rollout slots across the cluster. It equals the number of rollout cells multiplied by the concurrency limit per cell.

#### Experiment Logging and Analysis Tools

- **System efficiency.** Record `consumed_steps_per_gpu_hour` and `consumed_rollouts_per_gpu_hour` to measure consumption of valid steps and episodes, respectively.
- **Primary metrics.** Record `G`, `T_iter`, and `K`. Compare the valid step generation rate (`perf/throughput/valid_rollout_steps_per_s`) with the consumption rate (`perf/throughput/consumed_valid_steps_per_s`), and check for skipped, retried, or expired rollouts using `alpagym_payload_skips` and `alpagym_rollout_freshness`.
- **Component metrics.** Measure trainer data preparation, collation, GPU computation, checkpoint I/O, and P2R sends separately. On the rollout side, measure episode duration and the number of concurrent slots.

**Table 5-4. Tools for collecting and analyzing efficiency metrics**

| Tool | Purpose | Collection |
| --- | --- | --- |
| Prometheus | Collects throughput, queue depth, stage timings, weight synchronization, and GPU utilization via the DCGM exporter | Runs continuously and stores data in `prometheus/data` within the run directory |
| `alpagym-perf` | Reads Prometheus data from completed runs to analyze bottlenecks and stage timings | Post-run analysis |
| Nsight Systems | Aligns NVTX ranges from AlpaGym and AlpaSim to locate GPU contention and cross-process waits | Profiles a selected window on demand and incurs collection overhead |

### 5.2.2 Bottleneck Diagnosis

Use `trainer/step` to estimate `T_trainer`. Steady-state P2R takes about 1 s in these runs, so it can be omitted from the initial bottleneck estimate. Estimate `T_supply` from `T_episode` and the number of concurrent slots. When trainers are saturated, the controller's dispatch limit can suppress measured rollout throughput. Check the three metrics in Table 5-5 together.

- `perf/trainer/waiting_fraction` measures the fraction of trainer time spent waiting for rollout data.
- `perf/topology/inflight_fraction` measures dispatched rollouts that training has yet to consume as a fraction of the dispatch limit. In this topology, the limit is `(ceil(rollout cells × batch size per fetch × n_generation ÷ global batch) + 2) × global batch`. The controller pauses dispatch when it reaches the limit.
- `perf/topology/rollout_slot_utilization` divides the mean number of active rollouts in the measurement window by the cluster-wide concurrency limit.

A slightly rollout-bound allocation keeps trainer waits brief and limits the backlog of completed rollouts. When trainers are the bottleneck, in-flight rollouts may reach the dispatch limit, simulators may sit idle, and buffered rollouts may become stale. Cross-check the diagnosis against measured `T_trainer` and estimated `T_supply`.

**Table 5-5. Metrics for distinguishing rollout and trainer bottlenecks**

| Metric | Rollout-bound | Trainer-bound |
| --- | --- | --- |
| `perf/trainer/waiting_fraction` (trainer time spent waiting for data) | Clearly above 0 | Near 0 |
| `perf/topology/inflight_fraction` (in-flight fraction) | Well below 1 | Near 1 |
| `perf/topology/rollout_slot_utilization` (concurrent slot utilization) | Near 1 | Below 1 |
| Timing cross-check | `T_supply > T_trainer` | `T_supply < T_trainer` |
| Further investigation | Components of `T_supply` | Components of `T_trainer` |

### 5.2.3 Estimating a Balanced GPU Allocation

The two sides are balanced when `T_supply = T_trainer`. Expressing the global batch as the number of rollouts per trainer multiplied by the number of trainers gives the following estimate.

`rollout cells ÷ policy trainers = rollouts per trainer per iteration × T_episode ÷ (concurrent slots per cell × T_trainer)`

- Use measured values of `T_episode` and `T_trainer`. When an optimization changes either value, repeat the estimate with the new measurements.
- Cross-check the estimate with a slightly rollout-bound run. Over the same measurement window, estimate the supply rate per cell as `consumed rollouts ÷ window duration ÷ cells`. Estimate the consumption capacity per trainer as `consumed rollouts ÷ window duration ÷ (1 − trainer waiting fraction) ÷ trainers`. The two sides balance when their total rates are equal. Measure again if the number of samples per trainer changes.
- Divide the actual global batch size by the number of trainers to get the number of rollouts per trainer per iteration. Configuring a whole number of samples per trainer can change the global batch size when the allocation changes. In the 2B experiments, 7 + 9 used a global batch of 49 rollouts and 5 + 11 used 50.

## 5.3 Pipeline Optimization Experiments

This section measures the effects of optimizing rollout, policy training, and communication. [Section 5.4](#54-gpu-allocation-experiments) uses the resulting measured rates to estimate a GPU allocation and then tests nearby allocations to find the highest system throughput.

### 5.3.1 Optimizations

These results come from H20 experiments. Test configurations vary with the model and deployment scale. [AlpaGym repository](https://github.com/NVlabs/alpagym)

#### Communication

- **Enable `NCCL_NET=IB`.** Two-node point-to-point bandwidth rose from about 3.1 to 38.6 GB/s (about 12×). In a short 10B test, weight synchronization fell from about 15 s to 1 s. Table 5-8 reports the end-to-end results for 2B.
- **Send R2P data over NCCL.** Replacing disk transfer with NCCL produced a 2.38× end-to-end speedup in a short 10B test on two GPUs.
- **Skip the final P2R synchronization.** The skipped synchronization took 30.012 s in a short 10B test on two GPUs.

#### Rollout

- **Disable video output (`render_video=false`).** This saved about 31 s per episode in a short 10B test on two GPUs.
- **Prefetch batches (`prefetch_rollout=true`, requires `dp_shard_size=1`).** The worker fetches the next batch while the current batch runs, reducing slot idle time before it returns the batch. In the rollout-bound 2B run at 8 + 8, turning prefetching off reduced valid step consumption from 617 to 549 per GPU-hour, about 11% (Table 5-7).

#### Policy Training

- **Prefetch mini-batches during Cosmos-RL GRPO training.** This reduced total runtime by about 3% in a short 10B test on two GPUs.

### 5.3.2 Experimental Validation

**Table 5-6. Pipeline optimization experiment design**

| Experiment | Change | Allocation | Metrics |
| --- | --- | --- | --- |
| A | Disable batch prefetching (`cosmos.rollout.prefetch_rollout=false`). Hold `max_inflight_steps` at 4, the value used with prefetching enabled | 8 + 8 | Slot utilization, in-flight fraction, `consumed_steps_per_gpu_hour` |
| B | Compare `NCCL_NET=IB` with the default NCCL network. Run a separate 1 GiB NCCL send/receive bandwidth test with one GPU on each of two nodes | 6 + 10 | P2R, R2R, `T_trainer`, network in use, and inter-node bandwidth |

Place the component under test on the critical path. Measure the end-to-end effect of batch prefetching in a rollout-bound allocation and measure weight synchronization changes in a trainer-bound allocation. Record both stage timings and overall efficiency for every run.

#### Experiment A · Batch Prefetching

**Table 5-7. Batch prefetch results at 8 + 8**

| Metric | Prefetch on (run 1) | Prefetch on (run 2) | Prefetch off |
| --- | --- | --- | --- |
| `consumed_steps_per_gpu_hour` | 634 | 600 | 549 |
| `consumed_rollouts_per_gpu_hour` | 18.7 | 18.3 | 17.4 |
| `T_iter` (s) | 578 | 589 | 621 |
| Trainer waiting fraction | 23% | 28% | 33% |
| Slot utilization (full run) | 94% | 94% | 86% |
| Mean in-flight count as a fraction of the limit (192) | 72% | 72% | 41% |
| GPU utilization (rollout cell / policy trainer) | 87% / 73% | 86% / 69% | 77% / 63% |

The experiment notes label slot utilization as a full-run figure and list the other metrics under steady-state results. The calculation for the slot utilization row still needs to be checked against the experiment logs.

- **Rollout-bound.** With prefetching disabled, `consumed_steps_per_gpu_hour` fell from 617 (mean of the two enabled runs) to 549, a decrease of about 11%. `consumed_rollouts_per_gpu_hour` fell by about 6%, and the iteration duration increased by about 6%.
- **Trainer-bound.** In a separate 6 + 10 run, disabling prefetching without holding the dispatch limit fixed reduced it from 240 to 144. The controller paused dispatch when the limit was reached. Three rollout workers exited when they could not fetch scenes, and the job failed. Hold the dispatch limit fixed when comparing prefetch settings.

#### Experiment B · NCCL Network Selection

**Table 5-8. 2B training results at 6 + 10 and independent bandwidth test results**

| Metric | IB enabled (`NET/IB/0~5GDRDMA`) | Default network (Libfabric) |
| --- | --- | --- |
| Inter-node bandwidth (GB/s, separate test) | 38.63 | 3.14 |
| `T_trainer` (s) | 630 / 660 / 668 | 672 |
| Mean P2R duration (s) | 1.42 / 2.02 / 1.40 | 0.70 |
| Mean R2R duration (s) | 2.34 / 2.41 / 1.69 | 2.55 |
| `consumed_steps_per_gpu_hour` | 527 / 541 / 536 | 543 |

In the separate bandwidth test, IB reached about 38.6 GB/s and default Libfabric reached about 3.1 GB/s, a difference of about 12×. In the 2B training runs in Table 5-8, every IB run had a longer mean P2R duration and consumed fewer valid steps per GPU-hour than the single default-network run.

The 2B model synchronizes about 379 MiB each time. The separate bandwidth test implies a difference of only about 0.1 s in transfer time. The 10B model synchronizes about 20 GB each time. In the short 10B test, weight synchronization fell from about 15 s to 1 s.

Measure both the weight synchronization duration and end-to-end efficiency on the target model and cluster network to assess the value of `NCCL_NET=IB`.

## 5.4 GPU Allocation Experiments

### 5.4.1 Experimental Design

The experiments use `consumed_steps_per_gpu_hour` to compare end-to-end efficiency. Each group uses selected optimizations from Section 5.3 according to its recipe, including `render_video=false` and `NCCL_NET=IB`. Batch prefetching is configured separately for each group and is disabled in the four-node 10B experiments.

1. **Experiment A (2B, two nodes).** Measure a 6 + 10 baseline on 16 GPUs. Record efficiency, bottleneck metrics, `T_episode`, and `T_trainer`. Use Section 5.2.3 to predict the balance point, then measure adjacent GPU allocations.
2. **Experiment B (2B, four nodes).** Keep the samples per trainer and concurrency per cell unchanged for the corresponding allocations, and scale to 32 GPUs to test the balance trend and efficiency per GPU-hour. First test 12 + 20, 14 + 18, and 16 + 16. Then retain the continuous ratio predicted from the two-node baseline to select and test nearby four-node allocations.
3. **Experiment C (10B, two nodes).** Keep the GPU count fixed at 16, use 4 + 12 as the baseline, and predict and test nearby allocations. The workloads differ between experiments A and C, so compare changes against each experiment's own baseline.
4. **Experiment D (10B, four nodes).** Scale to 32 GPUs using Experiment C's dataset and training recipe. Compare an allocation obtained by doubling the best measured two-node allocation with the nearby candidate from the continuous ratio, and measure how efficiency per GPU-hour changes. See Table 5-14 for the results.

All GPU allocations are written as **policy trainers + rollout cells**. Table 5-9 lists the experiment configurations.

**Table 5-9. GPU allocation experiment configurations**

| Setting | Experiment A (2B, two nodes) | Experiment B (2B, four nodes) | Experiment C (10B, two nodes) | Experiment D (10B, four nodes) |
| --- | --- | --- | --- | --- |
| Objective | Measure the baseline, predict the balance point, and test nearby allocations | Check whether the best allocation holds at a larger scale | Check whether the prediction holds with a different model | Validate the allocation prediction and efficiency per GPU-hour at four nodes |
| Model and resources | Alpamayo 2 Edge (Edge CR3, CSD v2.0 recipe), 16 H20 GPUs on 2 nodes | Alpamayo 2 Edge, scaled to 32 H20 GPUs on 4 nodes | Alpamayo 1.5 10B, 16 H20 GPUs on 2 nodes | Alpamayo 1.5 10B, scaled to 32 H20 GPUs on 4 nodes |
| GPU allocation | 6 + 10 (baseline), 5 + 11, 7 + 9, 8 + 8 | 12 + 20, 14 + 18, 16 + 16; additional tests at 13 + 19 and 15 + 17 | 4 + 12 (baseline), 5 + 11, 6 + 10, 8 + 8 | 9 + 23, 10 + 22, 11 + 21, and 12 + 20 (Table 5-14) |
| Global batch | 48, 50, 49, and 48 for the listed allocations, with 8, 10, 7, and 6 per trainer (`n_generation=1`) | 96, 98, and 96 for 12 + 20, 14 + 18, and 16 + 16, with 8, 7, and 6 per trainer (`n_generation=1`). The 13 + 19 and 15 + 17 tests use 91 and 90 | Typically 48 (16 scenes × 3). The 5 + 11 run uses 45. The listed allocations use 12, 9, 8, and 6 per trainer | 81, 90, 99, and 108, respectively, with nine per trainer (`n_generation=3`) |
| Scenes and iterations | 20 scenes, 10 iterations | The same 20 scenes, 10 iterations; 50 passes through the scene pool provide 1,000 rollouts | 125 scenes from `perf_baseline`, 15 iterations | The same 125 scenes as Experiment C, 15 iterations |

Experiments A and B use `n_generation=1` for system performance measurement. Section 5.1.3 describes the conditions for computing group-relative advantages. These results validate execution and efficiency, rather than policy convergence or driving-quality improvements. Experiment B uses four concurrent simulations per cell, with prefetching and `NCCL_NET=IB` enabled and MPS disabled. For corresponding allocations, both the GPU count and global batch double from two to four nodes, making this a weak-scaling comparison.

### 5.4.2 Experimental Validation

#### Baselines and Predicted Balance Points

Use the measured two-node baseline timings to estimate `k = rollout cells / trainers` as in Section 5.2.3. The continuous trainer fraction is `r = 1 / (1 + k)`. When scaling to `N` GPUs, keep `r`, calculate `N × r`, and test the whole-GPU allocations immediately below and above the estimate. This assumes trainer duration scales approximately linearly with samples per GPU and that supply capacity per cell stays constant.

**Table 5-10. Baseline measurements and predicted allocations**

| Metric | 2B baseline (6 + 10) | 10B baseline (4 + 12) |
| --- | --- | --- |
| `consumed_steps_per_gpu_hour` (valid steps per GPU-hour) | About 534 (527 / 541) | About 1,055 |
| `consumed_rollouts_per_gpu_hour` (rollouts per GPU-hour) | About 14.8 (15.0 / 14.5) | About 27.6 |
| `T_iter` (iteration duration) | About 640 s | About 364 s |
| `T_trainer` (`trainer/step`) | About 645 s | About 369 s |
| `T_episode` (`rollout/episode`) | About 392 s | About 244 s |
| `T_supply` (global batch × `T_episode` ÷ concurrent slots) | About 470 s | About 244 s |
| `perf/trainer/waiting_fraction` | About 0% | About 0% |
| `perf/topology/rollout_slot_utilization` | About 68% (full run) | About 54% |
| `perf/topology/inflight_fraction` | About 85% (full run) | About 91% |
| GPU utilization (rollout cell / policy trainer) | About 52% / 98% | About 33% / 93% |
| **Bottleneck** | **Trainer-bound** | **Trainer-bound** |
| **Predicted continuous ratio `r` (trainer GPUs / total GPUs, four concurrent slots per cell)** | **`r ≈ 0.4513`**. For example, 16 GPUs give 7.22 trainers, rounding to **7 + 9**. With 32 GPUs, 14.44 trainers round to **14 + 18**. | **`r ≈ 0.3351`**. For example, 16 GPUs give 5.36 trainers, rounding to **5 + 11**. With 32 GPUs, 10.72 trainers round to **11 + 21**. |

#### Experiment A · Two-Node GPU Allocation with the 2B Model

The 6 + 10 baseline measured `T_trainer ≈ 645.188 s` and `T_episode ≈ 392.248 s`. With eight rollouts per trainer and four concurrent slots per cell, `k ≈ 1.216` and `r ≈ 0.4513`. On 16 GPUs this gives 7.22 trainers, with nearby allocations of 7 + 9 and 8 + 8.

**Table 5-11. GPU allocation for Alpamayo 2 Edge on two H20 nodes**

| GPU allocation | Valid steps per GPU-hour | Rollouts per GPU-hour |
| --- | --- | --- |
| 5 + 11 | 450 (0.84× baseline, predicted 0.83×) | 12.1 (0.82×) |
| 6 + 10 (baseline) | 534 | 14.8 |
| 7 + 9 | **712** (1.33× baseline, predicted 1.17×) | **19.6** (1.32×) |
| 8 + 8 | 617 (1.16× baseline, predicted 1.10×) | 18.5 (1.25×) |

- **7 + 9 gave the highest efficiency among the tested allocations** and was consistent with the prediction of 7.22 trainers. Compared with the 6 + 10 baseline, it consumed about 32% more rollouts and 33% more valid steps per GPU-hour. Compared with 8 + 8, it consumed about 6% more rollouts and 15% more valid steps per GPU-hour. The rollout difference was slightly above the 1% to 3.5% run-to-run variation. The controller logs showed about a 5% difference in iteration duration, while the performance metrics showed about 17%. Report the measurement source when comparing these timings.
- **The bottleneck shifted between 7 + 9 and 8 + 8.** Trainer waiting fractions were 0%, 0%, 0.5%, and 25.5% for 5 + 11, 6 + 10, 7 + 9, and 8 + 8, respectively. The 7 + 9 configuration was close to balance. At 5 + 11, rollout cell GPU utilization was about 24%.

#### Experiment B · Four-Node Scaling with the 2B Model

Applying the baseline ratio `r ≈ 0.4513` from Experiment A to 32 GPUs predicts about 14.44 trainers. The nearby allocations are 14 + 18 and 15 + 17. Doubling the measured 7 + 9 allocation also gives 14 + 18. Keeping the continuous ratio identifies 15 + 17 as a second candidate.

**Table 5-12. GPU allocation for Alpamayo 2 Edge on four H20 nodes**

| GPU allocation | Valid steps per GPU-hour | Rollouts per GPU-hour |
| --- | --- | --- |
| 12 + 20 | 537.5 | 14.45 |
| 13 + 19 | 652 | 17.7 |
| **14 + 18 (scaled proportionally from 7 + 9 on two nodes)** | **706** | **19.6** |
| 15 + 17 | 639 | 18.5 |
| 16 + 16 | 617 | 18.15 |

- **The four-node allocation trend agrees with Experiment A.** The highest efficiency in Experiment A was at 7 + 9. Its four-node counterpart, 14 + 18, had the highest efficiency among all tested four-node allocations, close to the predicted 14.44 trainers. It consumed about 31% more valid steps and 36% more rollouts per GPU-hour than 12 + 20, and about 14% more valid steps and 8% more rollouts than 16 + 16. This supports Experiment A's approach of balancing training and rollout resources; repeat runs are still needed to establish the range of gains.
- **The bottleneck shift also agrees with Experiment A.** Like 6 + 10 on two nodes, 12 + 20 was trainer-bound, with no trainer waiting for data. Like 8 + 8, 16 + 16 became rollout-bound, with trainers waiting about 26% of the time. At 14 + 18, trainers did not wait for data and training remained the main constraint. At 15 + 17, trainers waited 16% of the time, indicating that rollout supply had begun to limit throughput.
- **Scaling from two to four nodes was close to linear.** For 7 + 9 → 14 + 18, both the GPU count and global batch doubled. Valid steps per GPU-hour remained close, changing from 712 to 706, while total throughput reached about 1.98× the two-node value. This indicates good scalability for this workload between two and four nodes.

#### Experiment C · Two-Node GPU Allocation with the 10B Model

The 4 + 12 baseline measured `T_trainer ≈ 369 s` and `T_episode ≈ 244 s`. With 12 rollouts per trainer and four concurrent slots per cell, `k ≈ 1.984` and `r ≈ 0.3351`. On 16 GPUs this gives 5.36 trainers, with nearby allocations of 5 + 11 and 6 + 10.

**Table 5-13. GPU allocation for Alpamayo 1.5 10B on two H20 nodes**

| GPU allocation | Valid steps per GPU-hour | Rollouts per GPU-hour |
| --- | --- | --- |
| 4 + 12 (baseline) | 1,055 | 27.6 |
| 5 + 11 | **1,385** (1.31× baseline, about 1,310 predicted) | **32.8** (1.19×) |
| 6 + 10 | 1,330 (1.26× baseline, about 1,270 predicted) | 32.7 (1.18×) |
| 8 + 8 | 1,070 (1.01× baseline, about 1,020 predicted) | 25.3 (0.92×) |

- **5 + 11 and 6 + 10 consumed rollouts at nearly the same rate** (32.8 vs. 32.7 per GPU-hour), consistent with the prediction of 5.36 trainers. The 5 + 11 allocation had the highest valid step consumption among the tested configurations. Compared with the 4 + 12 baseline, it consumed about 31% more valid steps and 19% more rollouts per GPU-hour.
- **The bottleneck shifted between 5 + 11 and 6 + 10.** Trainer waiting fractions were 0%, 1%, 22%, and 55% for 4 + 12, 5 + 11, 6 + 10, and 8 + 8, respectively.

#### Experiment D · Four-Node Scaling with the 10B Model

Applying the baseline ratio `r ≈ 0.3351` from Experiment C to 32 GPUs predicts about 10.72 trainers, with nearby allocations of 10 + 22 and 11 + 21. Doubling the measured 5 + 11 allocation also gives 10 + 22. The 9 + 23 and 12 + 20 runs extend the comparison to allocations with fewer and more trainers.

The four-node runs retain the 10B dataset and training recipe: 125 scenes, GRPO, `replay_optimization_iterations=1`, `n_generation=3`, four concurrent simulations per cell, and batch prefetching disabled. Each trainer consumes nine rollouts, giving global batches of 81, 90, 99, and 108. Each run completed 15 training iterations. Metrics use the original final-65% `alpagym-perf` window and all 32 H20 GPUs.

**Table 5-14. GPU allocation for Alpamayo 1.5 10B on four H20 nodes**

| GPU allocation | Valid steps per GPU-hour | Rollouts per GPU-hour |
| --- | --- | --- |
| 9 + 23 | 1,170 | 27.5 |
| **10 + 22** | **1,250** | **29.6** |
| 11 + 21 | 1,200 | 28.2 |
| 12 + 20 | 1,200 | 28.4 |

- **10 + 22 had the highest throughput among the four tested allocations.** Compared with 10 + 22, 9 + 23 consumed about 6.4% fewer valid steps and 7.1% fewer rollouts per GPU-hour. Valid step consumption per GPU-hour was also lower at 11 + 21 and 12 + 20.
- **9 + 23 and 10 + 22 were both trainer-bound.** Trainers spent 0% of their time waiting for data in both runs. With 11 or 12 trainers, waiting rose to 9% and 20%, respectively, as rollout supply became more limiting.
- **Per-GPU efficiency decreased from two to four nodes.** The 5 + 11 → 10 + 22 comparison keeps nine rollouts per trainer while doubling both the GPU count and global batch. Valid steps per GPU-hour changed from 1,385 to 1,250, retaining about 90%. The continuous ratio helps select nearby candidates; efficiency and the best whole-GPU allocation must still be measured after scaling.

#### Experiment Summary

The four experiments use trainer and rollout timings from the two-node baselines to estimate the continuous fraction of GPUs assigned to trainers. They then test the resulting allocations on two and four nodes.

**Experiments A and C validated the allocation prediction at the baseline scale.** On the same 16 GPUs, the predicted trainer counts were 7.22 for 2B and 5.36 for 10B. The corresponding integer allocations, 7 + 9 and 5 + 11, had the highest measured throughput among those tested for each model.

**Experiments B and D showed that the two-node ratios can guide allocation selection on four nodes.** Applying the same ratios to 32 GPUs predicted 14.44 trainers for 2B and 10.72 for 10B. The highest measured throughput came from 14 + 18 and 10 + 22, both among the adjacent integer allocations for their model. A two-node baseline can therefore narrow the four-node search. Measure throughput for the allocations on both sides of the prediction to choose between them.

##### Further Optimization

- **Use system throughput to choose the allocation, and use GPU utilization and waiting time to identify bottlenecks.** In Experiment D, 9 + 23 had higher trainer GPU utilization, but 10 + 22 achieved the highest throughput and its trainers spent no time waiting for data. Start from 10 + 22 and profile the training side first.
- **Rebalance GPU allocation after speeding up either side.** If faster training leaves trainers waiting for data, test assigning more GPUs to rollout. If faster rollout can keep trainers supplied with fewer GPUs, test assigning the freed GPUs to training. Remeasure both durations, recalculate the continuous ratio, and compare measured throughput at the original allocation and the new candidates.

![Trainer and rollout GPU utilization and normalized throughput for Experiments A–D](assets/alpagym_gpu_utilization_abcd.png)

**Figure 5-5. GPU utilization and normalized throughput for Experiments A–D.** The left axis shows mean GPU utilization for each role. The right axis shows valid steps consumed per GPU-hour, normalized to the best value within each experiment. Each point uses the final 65% of the corresponding run and averages repeats where available.
