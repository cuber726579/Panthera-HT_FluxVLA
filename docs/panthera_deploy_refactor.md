# Panthera 实机部署（`deploy/`）模块化重构方案

本文档针对当前 `deploy/` 目录在实机异步推理（`async`）与实时动作分块（RTC）场景下暴露出的架构耦合、实时性抖动及调度脆弱性问题，给出基于 **6 核心模块 + 3 运行时进程** 的解耦重构方案与分阶段迁移路径。

---

## 1. 现状诊断：为什么要重构？

重构前，`deploy/` 由早期单文件验证脚本逐步堆叠演化而来（`deploy/rollout_panthera.py` 单文件达 1420 行），在工程结构与实时控制上存在四类核心缺陷：

### 1.1 架构孤岛与重复造轮子
* **单文件双环境自举**：启动一次需经历 3 次解释器切换（系统 `python3` 运行 `launch_panthera.py` $\rightarrow$ `exec` 切入 `panthera` 环境运行 `rollout_panthera.py` $\rightarrow$ `Popen` 切入 `fluxvla` 环境再次运行同一个 `rollout_panthera.py --worker`）。大量 `torch`、`Panthera_lib`、`pyrealsense2` 被迫藏在函数内做延迟导入，模块边界完全模糊。
* **两套策略加载栈并存**：`rollout_panthera.py` 内的 `Policy` 硬编码了 PI0.5 的权重加载与差分解码；接入 LingBot V2 时又新增 `deploy/lingbot_panthera.py` 包装 `serving/policy.py`，导致 `if backend == "lingbot-v2"` 分支散落在参数解析、预检和 worker 多处。
* **无法复用远程算力**：通过临时 `.npz` 文件 + `stdin/stdout` 管道做本机父子进程通信，无法对接主仓库已有的 `fluxvla/engines/runners/serving/`（ZMQ 服务），既迫使重负载 4B/6B 模型与工控机抢占资源，也无法透明切换到远程 GPU 服务器（如 `4090` / `5090` / `A100`）。

### 1.2 实时控制线程与高吞吐 I/O 共享单一 Python GIL
在同一个 `panthera` 进程内同时运行 **5 个线程 + 3 个子进程管道**：
1. `panthera-control`：30 Hz 电机闭环与看门狗喂狗（周期 `33.3 ms`，反馈超时阈值仅 `0.5 s`）；
2. 两路 RealSense 30 fps 采图线程（每帧 `.copy()` 分配 `921 KB`）；
3. `camera-recorder` 线程：60 fps 向两个 `ffmpeg`（`libx264`）子进程非阻塞写管道并刷盘 `frames.jsonl`；
4. 主线程 `run_async`：`5 ms` 轮询抢锁、二次拷贝图像、**每次推理连续做两次同步 `np.savez` 压缩写盘**（观测存档一次 + IPC 临时文件一次，每次共写约 `3.7 MB`）。

一旦进程内出现图像内存回收（GC）、C 扩展未释放 GIL 的短暂阻塞、懒启动 `ffmpeg` 或磁盘/总线抖动超过 `500 ms`，30 Hz 控制线程就会触发 `Motor feedback stopped updating` 急停。

### 1.3 `async + RTC` 调度的确定性冷启动崩溃与时钟漂移
* **冷启动延迟盲区导致第 2 块必崩**：
  1. 启动后无模型预热（warmup），且 `run_async` 中对 `prefix_len == 0` 的首块推理跳过 `delay.observe(elapsed)`；
  2. 第 2 块（Chunk 1）盲目按默认 `rtc_initial_delay_s = 0.3s` 预留 `prefix_len = 11`（仅 `0.367s` 预算），并干等 `cursor == 25` 才发起请求；
  3. 对于稳态耗时 `> 0.4s` 的模型（如 LingBot V2 eager 约 `0.64s~1.6s`），Chunk 1 返回时 `cursor` 已越过 `boundary (36)`，整块预测被 `ActionBuffer.accepts()` 丢弃；
  4. 随后 `delay.observe()` 将新 `prefix_len` 更新至 `22+`，而缓冲区剩余步数仅剩寥寥几步，下一轮调用 `ActionBuffer.reserve(prefix_len)` 直接抛出 `RuntimeError(Insufficient action buffer for inference delay)` 中止运行。
* **离散 tick 计数代替单调时钟**：`ActionBuffer` 按控制循环发出的步数计数，一旦控制线程因抖动偏离精确 `1 / control_hz`，轨迹索引便与真实物理时间脱节。
* **禁止 `async` 模式做 `dry-run`**：参数校验直接拦截了 `inference_mode=async` + `mode=dry-run`，导致无法在不给电机发力的安全前提下联调相机、SDK 反馈与 RTC 调度时序。

### 1.4 生命周期短命与非关键故障耦合
* **单回合重载模型**：每次启动加载十余 GB 分片权重，跑完单次 `max_steps` 后即销毁进程，下一回合需重新耗时加载与编译算子。
* **非关键子系统反向炸停主控**：`FrameRecorder` 录像队列满或策略/SDK 坐标往返出现 `> 1e-9` 浮点误差时，直接抛未捕获异常打断正在运动的机械臂控制流。
* **配置传递繁琐**：`launch_panthera.py` 将 YAML 拍平为约 90 个命令行参数传给 `rollout_panthera.py` 再转存 `worker.json`，增改一个字段需同步修改 4 处。

---

## 2. 重构设计原则

1. **硬实时隔离**：机械臂 CAN 通信与轨迹插值运行在**独立进程**中，独占干净的解释器与 GIL，绝不混入图像拷贝、视频编码或磁盘写入。
2. **推理服务统一化**：`deploy/` 内**零 `torch` / CUDA 依赖**，模型加载与前向统一交由 `fluxvla/engines/runners/serving/` 承载；通过配置 `endpoint` 即可在本机进程通信与远程 GPU 服务器之间无缝切换，且模型常驻跨回合复用。
3. **单调时钟与优雅降级**：轨迹缓冲以 `time.monotonic_ns()` 为基准；当偶发推理超时导致缓冲耗尽时，控制端自动执行有加速度约束的**平滑减速保持（brake-to-hold）**并请求恢复块，而非直接崩溃；录像拥塞仅丢帧告警，绝不影响控制安全。
4. **完整继承底层安全不变量**：保留并模块化现有的串口独占预检（`fuser` + VID/PID）、关节限位/跳变/跟踪误差保护、离散制动距离平滑（`braking_speed` / `acceleration_step`）及“正常退出平滑回零、硬件故障立即急停”的退出状态机。

---

## 3. 目标架构：6 核心模块 + 3 运行时进程

### 3.1 目录与模块结构

```text
deploy/
├── __init__.py
├── .gitignore
├── panthera/                 # 运行时核心与两个 Python 入口
│   ├── __init__.py           # 空文件
│   ├── config.py             # 配置、路径与 SDK 静态校验
│   ├── serve.py              # 构造命令并 exec 策略服务
│   ├── runner.py             # check、dry-run 与多回合 rollout
│   ├── policy_client.py      # ZMQ 客户端
│   ├── trajectory.py         # 安全投影、轨迹缓冲与延迟预算
│   ├── robot.py              # 独立实时控制进程
│   ├── cameras.py            # 双路采集
│   └── recorder.py           # 视频与遥测
├── scripts/panthera.sh       # 统一 Shell 入口
├── tools/replay_action_smoothing.py
├── configs/                  # 五份部署 YAML
├── tests/                    # 部署单元测试
└── runs/                     # 运行时录像与日志
```

从仓库根目录选择配置。服务端和客户端分别在两个终端启动：

```bash
profile=deploy/configs/openpi_panthera_15000_async.yaml
bash deploy/scripts/panthera.sh serve --config "$profile" --device cuda:0
bash deploy/scripts/panthera.sh check --config "$profile"
bash deploy/scripts/panthera.sh dry-run --config "$profile" --set robot.simulated=true --set cameras.simulated=true
# 实机交互回合
bash deploy/scripts/panthera.sh rollout --config "$profile"
```

`serve` 使用 `FLUXVLA_PYTHON` 执行 `python -m deploy.panthera.serve`，其余子命令使用 `PANTHERA_PYTHON` 执行 `python -m deploy.panthera.runner`。省略子命令时执行静态检查。相对 `--config` 路径从调用目录解析，YAML 内的 `${ROOT}` 指向仓库根目录。

### 3.2 运行时三进程拓扑

```mermaid
flowchart LR
    subgraph P1["进程 1：常驻策略服务 (fluxvla 环境，本机或远程 GPU)"]
        ZMQ["serving/zmq_server.py"] --> INF["serving/policy.py<br/>InferencePolicy (PI0.5 / LingBot V2)"]
    end

    subgraph P2["进程 2：编排与采集录制进程 (panthera 环境)"]
        CAM["4. cameras.py<br/>双路内存最新帧"] --> RUN["runner.py<br/>异步调度编排 + DelayBudget"]
        RUN <-->|"ZMQ (msgpack)<br/>本机免压缩 / 远程 JPEG"| CLI["5. policy_client.py"]
        CAM -.->|"非阻塞丢帧安全队列"| REC["6. recorder.py<br/>FFmpeg H.264 + JSONL"]
        RUN -.->|"异步事件日志"| REC
    end

    subgraph P3["进程 3：机械臂实时控制进程 (panthera 环境，独占 GIL)"]
        SHM["共享内存状态/轨迹槽"] <--> ROB["3. robot.py<br/>30~100Hz CAN 闭环 + 回零状态机"]
        ROB --> TRAJ["2. trajectory.py<br/>SDK 坐标安全校验与插值"]
    end

    CLI <-->|"tcp:// 或 ipc://"| ZMQ
    RUN <-->|"Pipe / SharedMemory<br/>提交已规划轨迹块 & 读取状态"| SHM
```

---

## 4. 六大核心模块详细设计

### 模块 1：`config.py`（配置与静态校验）
* **职责**：定义嵌套 `dataclass`（`DeployConfig`，包含 `RobotConfig`、`CameraConfig`、`TrajectoryConfig`、`PolicyEndpointConfig`、`RecorderConfig`、`SessionConfig`），直接读取 YAML，解析 `${ROOT}` / `${SDK_ROOT}` 与环境变量覆盖（`INFERENCE_MODE`、`RTC_METHOD`、`POLICY_ENDPOINT` 等）。
* **改进点**：
  * 废除“YAML $\rightarrow$ 90 个 CLI 参数 $\rightarrow$ `worker.json`”的三重转换；命令行仅保留 `mode`、`--config` 与少量 `--set key=val` 覆盖项。
  * 在加载期完成与 SDK `Follower.yaml` 的静态交叉校验（力矩上限、速度上限、夹爪行程、相机序列号唯一性），`check` 模式无需启动任何子进程即可毫秒级验证配置。
* **依赖边界**：标准库 + `PyYAML`。

### 模块 2：`trajectory.py`（坐标变换、安全限幅与轨迹调度）
* **职责**：承载全部与硬件无关的运动学约束与 RTC 时间轴对齐逻辑。
* **核心组件与改进点**：
  1. **`JointMapping`**：仅在“读取关节状态喂给策略”和“收到策略预测动作转入控制器”两个边界做一次 `to_policy()` / `to_sdk()` 转换；**控制器与缓冲区内部统一使用 SDK 物理关节坐标（`float64`）**，彻底消除往返转换和 `atol=1e-9` 比较导致的脆弱报错。
  2. **安全投影器（`SafetyProjector`）**：整合现有的 `guard_target`、`braking_speed`、`acceleration_step` 与 `validate_committed_target`，确保任意目标跳变、超速及近限位制动均满足离散加速度与关节硬限位。
  3. **时钟驱动 `TrajectoryBuffer`（替代原离散 `ActionBuffer`）**：
     * 每个动作点绑定目标单调时间戳 $t_k = t_{\text{origin}} + k \cdot \Delta t$；
     * `reserve(now, prefix_duration)` 根据当前真实时间锁定未来 `[now, now + prefix_duration]` 的已承诺前缀，导出对齐策略采样周期的 `rtc_actions`；
     * **超时优雅降级**：若新块在越过 `boundary` 后才到达，或剩余轨迹不足以覆盖下次推理延迟，**不再抛异常炸停**，而是由控制器自动沿用 `acceleration_step` 平滑减速至零速保持（hold），同时编排器立刻发起一次短前缀或 `prefix_len=0` 的重同步推理。
  4. **`DelayBudget`**：支持启动预热样本注入（消除首块冷启动盲区），采用滑动窗口 P95 + 安全余量计算所需前缀步数，并自动校验 `execute_steps` 是否大于预算下限（不足时自动告警或上调触发提前量）。
* **依赖边界**：仅依赖 `numpy` 与标准库，100% 离线可测，直接复用于 `replay_action_smoothing.py`。

### 模块 3：`robot.py`（独立实时控制进程）
* **职责**：独占 `Panthera_lib` 与串口访问，保证电机心跳、安全监控与平滑退出不受外部干扰。
* **核心机制**：
  * **串口安全预检**：启动前执行 `sdk_serial_ports()`（VID/PID 过滤）与 `fuser` 占用检查。
  * **独立进程隔离（`RobotProcess`）**：通过 `multiprocessing`（`spawn` 上下文）启动独立进程。主编排进程通过轻量共享内存（实时暴露最新 `measured`、`last_target`、缓冲游标、健康状态码）与命令管道（提交新规划好的 SDK 轨迹段、触发回合复位或退出）与之交互。
  * **支持全功能 `dry-run`**：当 `dry_run=True` 时，控制进程正常打开串口读取电机状态、运行全部 `TrajectoryBuffer` 推进与安全校验，仅跳过 `Joint_Pos_Vel()` 和 `gripper_control()` 的物理下发，并在内部模拟目标推进。这样可在零物理风险下完整压测 `async + RTC + 双相机 + 录像` 的真实时序。
  * **多回合复位与安全退出**：提供显式 `home()` 指令（回合间平滑回零，无需销毁进程）与退出清理状态机（正常退出/`Ctrl+C` 屏蔽二次中断并执行 `_brake_to_hold` $\rightarrow$ `_return_to_zero` $\rightarrow$ `set_stop`；电机故障或反馈超时则跳过回零立即 `set_stop`）。
* **依赖边界**：标准库 + `numpy` + `Panthera_lib` + `trajectory.py`。

### 模块 4：`cameras.py`（纯内存多路相机采集）
* **职责**：管理双路 RealSense（`cam_high`、`cam_left_wrist`）生命周期、预热与帧时间戳校验。
* **改进点**：
  * 彻底剥离对 `FrameRecorder` 的直接依赖，改用可选的非阻塞帧回调 `on_frame(camera_key, rgb, metadata)`；
  * 采集线程只负责 `wait_for_frames`、单调帧号/丢帧检测、更新内存最新帧引用并触发回调；
  * `read_latest(max_age_s)` 在读取时校验两路帧新鲜度与双路时间差（防止两路画面严重不同步喂给策略）。
* **依赖边界**：标准库 + `numpy` + `pyrealsense2`。

### 模块 5：`policy_client.py`（统一异步策略客户端）
* **职责**：向 `runner.py` 暴露统一的异步策略接口，屏蔽本机与远程通信细节。
* **核心接口**：
  ```python
  class PolicyClient:
      def get_status(self, timeout_s: float) -> dict: ...
      def warmup(self, dummy_obs: dict, runs: int = 2, *, rtc: dict | None = None) -> list[float]: ...
      def submit(self, obs: dict, *, rtc: dict | None = None, seed: int | None = None) -> int: ...
      def poll(self) -> dict | None: ...
      def cancel_pending(self) -> None: ...
      def close(self) -> None: ...
  ```
* **通信与性能细节**：
  * 底层采用非阻塞 ZMQ 套接字（`zmq.DEALER` / `zmq.REQ` + `zmq.Poller`）对接 `fluxvla/engines/runners/serving/`，协议复用 `serializers.py` 的 `msgpack` 格式；
  * **自适应压缩**：连接本机（`127.0.0.1` 或 `ipc://`）时默认设置 `compress=False`，省去 CPU 上的 JPEG 编解码耗时与画质损失；连接远程服务器（如通过 SSH 隧道或局域网连 `4090` / `A100`）时开启 `compress=True`（JPEG Q95，单次请求体积从 `1.84 MB` 降至约 `120 KB`）；
  * 启动阶段自动核对服务端 `get_status()` 返回的模型名称与 checkpoint 路径，防止连错权重。
* **依赖边界**：标准库 + `numpy` + `pyzmq` + `msgpack`（可选 `opencv-python` 用于远程 JPEG 压缩），**零 `torch` 依赖**。

### 模块 6：`recorder.py`（故障隔离的异步录像与遥测）
* **职责**：管理每个 episode 的日志目录、`parameters.json`、双路 `ffmpeg` H.264 视频流、`frames.jsonl`、`rollout.jsonl` 及可选原始观测保存。
* **改进点**：
  * **预启动编码器**：在回合开始前（机械臂运动前）完成 `ffmpeg` 子进程拉起与管道初始化，避免首帧懒启动带来的进程抖动；
  * **严格非致命隔离（Best-Effort Telemetry）**：录像与观测落盘全部走有界后台队列；若磁盘瞬时繁忙导致队列满，仅递增 `dropped_frames` 计数并打印速率受限告警，**严禁抛出异常中断 `runner.py` 或 `robot.py`**；
  * 观测保存（`save_observations`）从主循环同步 `np.savez` 移入后台录制线程异步写入。
* **依赖边界**：标准库 + `numpy` + 系统 `ffmpeg`。

### 编排入口：`runner.py`
* **职责**：串联 6 个模块，管理会话生命周期，代码量控制在 ~180 行以内。
* **标准运行流程（以 `rollout` / `dry-run` 为例）**：
  1. 加载并校验 `DeployConfig`；
  2. 连接 `PolicyClient`，校验服务端 `get_status()`。先用假观测预热普通推理和配置的 RTC 路径，再以 `policy.warmup_runs` 次稳态实测初始化 `DelayBudget`；
  3. 启动 `Cameras` 与独立的 `RobotProcess`（`dry-run` 时传 `dry_run=True`）；
  4. **多回合循环**：创建当前回合 `Recorder` $\rightarrow$ 运行 `sync` 或 `async` 编排循环 $\rightarrow$ 回合结束或按 `Ctrl+C` 时通知 `RobotProcess` 平滑回零并刷盘当前回合录像 $\rightarrow$ 终端提示继续下一回合、修改语言指令或安全退出（全过程无需重新加载模型）。

---

## 5. 主仓库 `serving/` 侧需配套的 2 处轻量改动

为了让 `deploy/` 彻底删掉私有的 `Policy` 和 `LingBotPantheraPolicy`，主仓库 `fluxvla/` 仅需补齐以下两处极小切口：

1. **ZMQ 服务端透传 `rtc` 与 `seed` 参数**
   `fluxvla/engines/runners/serving/policy.py` 中的 `InferencePolicy.predict_action(obs, ..., seed=None, rtc=None)` 已经实现了完整的 RTC 前缀归一化与推理注入，但 `zmq_server.py`（`L226-235`）和 `distributed_server.py` 的 `predict_action` 端点尚未把请求字典中的 `rtc`、`seed` 透传进去。只需在端点签名中接收 `rtc: dict | None = None, seed: int | None = None` 并传给 `policy.predict_action(...)`，同时在响应中附带 `rtc_method` 与 `rtc_prefix_len` 即可。
2. **为 `DenormalizeDeltaAction` 补齐 `normalize_actions(targets, state)`**
   目前 LingBot V2 的解码器（`fluxvla/transforms/lingbot_robotwin.py:115`）已实现 `normalize_actions()` 供 `InferencePolicy` 反向重基准化 RTC 前缀；而 PI0.5 使用的 `DenormalizeDeltaAction` 尚未实现该同名方法（原逻辑散落在 `rollout_panthera.py:202-207` 中）。将该差分重基准化 + 分位数归一化 + 动作维度零填充迁移为 `DenormalizeDeltaAction.normalize_actions()` 后，`serving/` 即可原生统一支持 PI0.5 与 LingBot V2 的全部 RTC 模式。

---

## 6. 分阶段平滑迁移计划

为保证实机安全，建议分 4 个独立可验证的阶段增量演进，每阶段均可随时回退：

| 阶段 | 改造内容 | 验收标准 |
| :--- | :--- | :--- |
| **Phase 1<br>统一推理服务** | 1. 补齐 `serving/zmq_server.py` 的 `rtc`/`seed` 透传与 `DenormalizeDeltaAction.normalize_actions()`；<br>2. 实现 `deploy/panthera/policy_client.py`；<br>3. 编写本机/远程 ZMQ 冒烟测试。 | 同一组观测与固定噪声下，通过 `policy_client` 调 `serving` 的 PI0.5 / LingBot V2（含 `none`/`prefix`/`guidance`）输出与原实现数值误差 $< 10^{-5}$；支持远程 GPU 节点推理。 |
| **Phase 2<br>抽出配置与轨迹核** | 1. 实现 `deploy/panthera/config.py` 与 `deploy/panthera/trajectory.py`（统一 SDK 坐标、时钟驱动 `TrajectoryBuffer`、预热初始化 `DelayBudget`、超时优雅制动降级）；<br>2. 迁移并扩充 `tests/` 单测与历史日志回放。 | 单元测试覆盖“稳态延迟 > 初始预算”、“偶发推理超时恢复”、“近限位制动平滑”全部通过，不再出现第 2 块 `Insufficient action buffer` 崩溃。 |
| **Phase 3<br>实时控制进程隔离与异步录像** | 1. 实现独立进程版 `deploy/panthera/robot.py`、`deploy/panthera/cameras.py`、`deploy/panthera/recorder.py`；<br>2. 打通支持 `async + RTC` 的 `dry-run` 模式。 | 真机连接双相机 + 机械臂串口连续跑 10 分钟 `async + RTC dry-run`（含人为注入磁盘写入压力与推理延迟抖动）：电机反馈零超时、录像队列满仅丢帧不中断控制。 |
| **Phase 4<br>切换多回合 `runner.py` 并清理** | 1. 上线 `deploy/panthera/runner.py`（启动自动 warmup + 多回合交互循环），更新 `deploy/configs/*.yaml`；<br>2. 实机 `rollout` 验收通过后，删除 `launch_panthera.py`、`lingbot_panthera.py` 与旧 `rollout_panthera.py`。 | 实机 PI0.5 与 LingBot V2 同步/异步/RTC 模式稳定完成多回合抓取与平滑回零，`deploy/` 总代码量收敛且模块职责单一。 |
