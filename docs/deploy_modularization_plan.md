# `deploy/` 模块化重构方案

> **严格改动边界**：本次重构**仅限 `deploy/` 目录内部**，不修改 `fluxvla/`、`configs/`、`scripts/`、`test/` 等 FluxVLA 主仓库代码；`deploy/` 继续保持零 `torch` / 零 `fluxvla` Python 导入，完整保留「三进程硬实时隔离」与全部硬件安全不变量（包括 `origin/main` 最新的 180 Hz 相位锁定子拍调度 `_advance_tick` 及 RealSense 手动曝光/增益/白平衡控制）。
>
> **交互式与静态架构图**：本文内嵌 5 张由 [deploy_architecture_sketch.html](./deploy_architecture_sketch.html) 渲染导出的独立矢量流程图（[docs/assets/](./assets/)，GitHub 与 IDE Markdown 预览均可直接清晰显示）；如需点击节点查看 I/O 面板或模拟扩展接入，可直接在浏览器中打开同目录下的 [deploy_architecture_sketch.html](./deploy_architecture_sketch.html)。

---

## 1. 背景与现状诊断

在 `main`（`69128ee`）分支上，`deploy/panthera/` 已完成第一阶段“三进程隔离 + ZMQ 服务化”（参见 [panthera_deploy_refactor.md](./panthera_deploy_refactor.md)），但在叠加 **DAgger 双臂遥操**、**180 Hz `mit_all` 相位锁定控制**、**RealSense 手动传感器参数** 与 **多模型（PI0.5 / RTC Kernel / LingBot V2）** 后，内部存在 6 类主要耦合：

| 痛点类别 | 现状表现 | 目标解法 |
| :--- | :--- | :--- |
| **循环依赖** | `deploy/panthera/config.py` ↔ `deploy/panthera/leader.py`（延迟导入 `JointLimits`）；`deploy/panthera/robot.py` ↔ `deploy/panthera/dual_control.py` | 共享原语下沉至 `deploy/core/types.py`；控制循环与控制器状态机解耦，形成严格 DAG |
| **单文件职责过载** | `deploy/panthera/robot.py`（575+ 行）混杂串口预检、从臂驱动、IPC 协议、单臂循环、父进程代理 5 层职责 | 拆为 `deploy/control/{ipc,loop,process,single_arm}.py` + `deploy/robots/panthera/{preflight,follower}.py` |
| **单/双臂逻辑重复** | `_control()` 与 `dual_control()` 重复实现 200+ 行时钟/MIT 插值/stale 保位/RPC/停机；`runner.py` 重复实现 `run()` 与 `_collect()`；`RobotConfig` 与 `DaggerConfig` 存两份 MIT 参数（外加 `_mit_params()` 伪装） | 统一 `ControlLoop`（保留 `_advance_tick` 相位锁定）+ `ArmController` 协议；统一 `SessionRunner` + `SessionHook`；统一 `MITConfig` / `MITParams` |
| **录像隐式语义分裂** | `deploy/panthera/recorder.py` 通过 `self.dual` 布尔嗅探切换初始化强失败、同步写盘与分段统计 | 改为显式 `RecorderPolicy(strict_init, sync_events, track_segments)` |
| **三维度硬编码** | 6+1=7 自由度写死在 8 个文件；双摄 `('cam_high', 'cam_left_wrist')` 与 RealSense 传感器参数写死在多处；模型特判写死在 `config.py` / `serve.py` | 引入 `RobotSpec` + 三大 Registry 插槽：`deploy/policies/`、`deploy/cameras/`、`deploy/robots/` |
| **配置重复拷贝** | 8 份 `deploy/configs/*.yaml` 各自复制 ~50 行相同机械臂与双摄参数 | 改为 `deploy/configs/base/` + `deploy/configs/local/` 按段继承，落盘 `parameters.json` 时完全展开且绝不含 `base` |

### 1.1 现状依赖与重构解耦对比图（Before → After）

![现状痛点诊断与重构解耦对比](./assets/deploy_before_coupling.svg)

<details>
<summary>展开查看 Mermaid 源码（现状依赖图）</summary>

```mermaid
flowchart TD
    SH["deploy/scripts/panthera.sh"] --> SERVE["panthera/serve.py"]
    SH --> RUNNER["panthera/runner.py (run + _collect 重复)"]

    SERVE --> CFG["panthera/config.py (模型+SDK校验混杂)"]
    RUNNER --> CFG
    RUNNER --> CAM["panthera/cameras.py (硬编码 2 路 RealSense)"]
    RUNNER --> TRAJ["panthera/trajectory.py (硬编码 6+1 维)"]
    RUNNER --> CLI["panthera/policy_client.py (硬编码双摄与 7D)"]
    RUNNER --> REC["panthera/recorder.py (self.dual 隐式分叉)"]
    RUNNER --> ROB["panthera/robot.py (5层职责混杂)"]
    RUNNER --> TRG["panthera/trigger.py"]

    CFG -.->|"循环依赖 1: JointLimits"| LDR["panthera/leader.py (错放共用原语)"]
    ROB --> CFG
    ROB --> LDR
    ROB -.->|"循环依赖 2: dual_control"| DUAL["panthera/dual_control.py (重复伺服循环)"]
    DUAL --> ROB
    DUAL --> LDR
```

</details>

---

## 2. 目标目录结构与总体架构图示

### 2.1 目标目录树（全部位于 `deploy/` 内部）

```text
deploy/
├── core/                         # 通用运行时内核（机型/模型/相机无关，零 SDK、零 torch）
│   ├── __init__.py
│   ├── types.py                  # RobotSpec, JointLimits, MITParams, ArmState, CameraFrame, Telemetry schema
│   ├── config.py                 # base/ + local/ 按段展开引擎、覆写优先级、委托校验、无 base 序列化
│   ├── trajectory.py             # N-DOF JointMapping, SafetyProjector, TeleopProjector, TrajectoryBuffer, DelayBudget
│   ├── policy_client.py          # 通用 ZMQ 客户端（动态 image_keys 压缩、按 action_dim 校验）
│   ├── serve.py                  # 通用策略服务启动器（调用 PolicyAdapter 拼装 CLI/env 并 execv）
│   ├── recorder.py               # H264VideoWriter + 显式 RecorderPolicy 的 N 路 Recorder
│   ├── trigger.py                # InputTrigger / KeyboardTrigger / EvdevTrigger / ScriptedTrigger
│   ├── scheduler.py              # InferenceScheduler（纯净 sync/async/RTC/prefill 调度状态机）
│   └── runner.py                 # 统一多回合 SessionRunner + RolloutHook / CollectionHook
│
├── control/                      # 通用独立实时控制进程框架（与具体机械臂 SDK 解耦）
│   ├── __init__.py
│   ├── ipc.py                    # ControlHealth, SharedStateBuffer (按 total_dof 构建), protected_cleanup
│   ├── loop.py                   # 唯一实时伺服循环 ControlLoop + 相位锁定 _advance_tick + 统一 error_pipe
│   ├── process.py                # RobotProcess（父进程代理，与单/双臂实现解耦）
│   ├── single_arm.py             # SingleArmController（纯状态机，实现 ArmController）
│   └── dual_arm.py               # DualArmController（原 DualControl，纯状态机，实现 ArmController）
│
├── policies/                     # 插槽 1：多模型部署侧适配（仅配置校验与 serve 参数映射，不含模型实现）
│   ├── __init__.py
│   ├── base.py                   # PolicyAdapter 协议与 PolicyRegistry
│   ├── pi05.py                   # PI05FlowMatching / PI05FlowMatchingInference / PI05FlowMatchingRTCInference
│   └── lingbot.py                # LingBotVLAV2
│
├── cameras/                      # 插槽 2：多相机适配（支持任意 N 路、异构后端）
│   ├── __init__.py
│   ├── base.py                   # CameraStream 协议与 CameraRegistry
│   ├── manager.py                # CameraHub（N 采集线程 + 1 回调线程、预热、新鲜度/偏斜校验）
│   ├── realsense.py              # RealSenseStream (pyrealsense2 + 手动曝光/增益/白平衡/工频抑制)
│   └── simulated.py              # SimulatedStream
│
├── robots/                       # 插槽 3：多机型适配
│   ├── __init__.py
│   ├── base.py                   # RobotAdapter / FollowerBackend / LeaderBackend 协议与 RobotRegistry
│   └── panthera/                 # Panthera-HT 完整实现
│       ├── __init__.py
│       ├── adapter.py            # PantheraAdapter（SDK YAML 校验、JointLimits、后端工厂）
│       ├── preflight.py          # USB VID/PID 过滤、selected_ports、fuser 占用检查
│       ├── feedback.py           # MotorFeedback（从臂与主臂共用，迁出原 leader.py）
│       ├── follower.py           # FollowerDriver / SDKBackend / SimulatedBackend（接收统一 MITParams）
│       └── leader.py             # LeaderDriver / SDKLeaderBackend / SimulatedLeaderBackend
│
├── configs/
│   ├── base/                     # 跨机器通用基座配置（入 Git；无本机路径与真实相机序列号）
│   │   ├── robot.yaml
│   │   ├── cameras.yaml
│   │   ├── trajectory.yaml
│   │   ├── policy.yaml
│   │   └── dagger.yaml
│   ├── model/                    # 模型配置模板（入 Git；继承 base/，外部路径统一为 path/to/xxx）
│   │   ├── pi05_sync.yaml
│   │   ├── pi05_async.yaml
│   │   ├── pi05_async_kernel.yaml
│   │   ├── pi05_dagger.yaml
│   │   ├── lingbot_v2_sync.yaml
│   │   └── lingbot_v2_async.yaml
│   └── local/                    # 机器专属配置（.gitignore 忽略，仅保留 .gitkeep；由 model/ 复制而来）
│       └── .gitkeep
├── scripts/panthera.sh           # 保持原入口命令兼容
├── tools/                        # 离线工具（动态读取展开后的 parameters.json，不再硬编码双摄/7D）
└── tests/                        # 现有单测全量通过 + 新增 base/model/local 展开、多模型/多相机/多机型测试
```

### 2.2 目标分层架构与严格 DAG 依赖图（After）

> 对应 [deploy_architecture_sketch.html](./deploy_architecture_sketch.html) Tab 1（带模块内矢量图示与点击 I/O 面板）。

![deploy/ 目标分层架构与严格 DAG 依赖图](./assets/deploy_layered_architecture.svg)

<details>
<summary>展开查看 Mermaid 源码（分层 DAG 图）</summary>

```mermaid
flowchart TD
    subgraph DEPLOY["deploy/ (严格内部重构 · 零 torch · 严格 DAG)"]
        subgraph L4["L4: 入口与离线工具"]
            CLI["scripts/panthera.sh (环境分发入口)"]
            TOOLS["deploy/tools/ (replay / export / bench)"]
        end

        subgraph L3["L3: deploy/core/ 通用会话与调度"]
            CFG["config.py (base/model/local 展开 + 委托校验)"]
            RUNNER["runner.py (统一 SessionRunner + Hook)"]
            SCHED["scheduler.py (Async / RTC 调度)"]
            PCLI["policy_client.py (ZMQ · SHM / JPEG)"]
            REC["recorder.py (N 路 H.264 + JSONL)"]
            TRG["trigger.py (键盘 / 脚踏触发)"]
            SERVE["serve.py (CLI 参数组装与拉起)"]
        end

        subgraph L2["L2: deploy/control/ 统一实时控制框架"]
            PROC["process.py + ipc.py (父进程代理 & SHM/Pipe)"]
            LOOP["loop.py (唯一 30/180Hz 实时循环)"]
            ARMS["single_arm.py | dual_arm.py (纯状态机)"]
        end

        subgraph L1["L1: 无依赖数学与契约基座"]
            TYPES["core/types.py (RobotSpec / JointLimits / MITParams)"]
            TRAJ["core/trajectory.py (N-DOF 安全投影 & Buffer)"]
        end

        subgraph L0["三大横向扩展插槽 (Registry 注入)"]
            SPOL["deploy/policies/ (pi05 · lingbot · +新模型)"]
            SCAM["deploy/cameras/ (manager · realsense · sim · +N路/新后端)"]
            SROB["deploy/robots/ (panthera/ · +Franka/SO101)"]
        end
    end

    subgraph FLUX["FluxVLA 主仓库 (只读边界 · 零改动)"]
        FSERVE["serving/serve.py & zmq_server.py"]
        FMOD["fluxvla/models/ (PI0.5 / LingBot / ...)"]
        FEXT["scripts/ & test/ (直接导入 deploy.core.*)"]
    end

    CLI -->|"YAML / CLI 模式"| CFG
    CLI --> RUNNER
    CLI --> SERVE
    TOOLS --> TRAJ
    TOOLS --> TYPES

    RUNNER --> CFG
    RUNNER --> SCHED
    RUNNER --> PCLI
    RUNNER --> REC
    RUNNER --> TRG
    RUNNER --> SCAM
    RUNNER -->|"Action Chunk (H x D) / reserve / mode"| PROC
    PROC -->|"状态快照 qpos (SHM) + 30Hz 遥测 (Queue)"| RUNNER

    PROC <-->|"Pipe RPC"| LOOP
    LOOP --> ARMS
    ARMS -->|"安全投影单步 (q, v)"| TRAJ
    TRAJ --> TYPES

    CFG --> TYPES
    SPOL -.->|"校验规则 & CLI 参数"| CFG
    SPOL -.->|"serve overrides"| SERVE
    SCAM -->|"N 路单帧 RGB (H x W x 3)"| RUNNER
    SCAM -->|"30fps 逐帧回调"| REC
    SROB <-->|"单步目标 (q, v, tau) / 电机反馈"| ARMS

    PCLI -->|"ZMQ: N路单帧 + qpos + RTC"| FSERVE
    FSERVE -->|"ZMQ: Action Chunk (H x D)"| PCLI
    SERVE -.->|"os.execv 启动命令"| FSERVE
    FSERVE <--> FMOD
    FEXT -.-> CLI
```

</details>

### 2.3 三进程运行时数据流拓扑图

> 对应 [deploy_architecture_sketch.html](./deploy_architecture_sketch.html) Tab 2（保留单帧 RGB / Action Chunk / 30·180Hz 单步伺服全链路数据流标注）。

![三进程运行时数据流拓扑图](./assets/deploy_three_process_dataflow.svg)

<details>
<summary>展开查看 Mermaid 源码（三进程数据流图）</summary>

```mermaid
flowchart LR
    subgraph P1["进程 1: Policy Server (fluxvla 环境 · 原生代码不改动)"]
        ZMQS["serving/zmq_server.py (get_status / predict_action)"]
        INF["InferencePolicy GPU (PI0.5 / LingBot / ...)"]
        LAUNCHER["由 deploy/core/serve.py + policies/*.py 经 execv 拉起"]
        ZMQS -->|"解码单帧 + qpos"| INF
        INF -->|"Action Chunk (H x D)"| ZMQS
    end

    subgraph P2["进程 2: Runner 主进程 (panthera 环境 · 编排 / 采图 / 录像)"]
        PCLI2["core/policy_client.py (动态 image_keys · SHM / JPEG)"]
        RUN2["core/runner.py + scheduler.py (SessionRunner + Hook + Trigger + RTC)"]
        CAM2["cameras/manager.py (N 采集线程 + 1 回调线程)"]
        REC2["core/recorder.py (N 路 FFmpeg H.264 + JSONL)"]

        CAM2 -->|"最新同步单帧 RGB (read_latest)"| RUN2
        CAM2 -->|"30fps 逐帧回调 (RGB + ts)"| REC2
        RUN2 -->|"单帧 + qpos + RTC"| PCLI2
        PCLI2 -->|"Action Chunk (H x D)"| RUN2
    end

    subgraph P3["进程 3: 独立实时控制进程 (spawn 独占 GIL · 零图像/磁盘 I/O)"]
        LOOP3["control/loop.py (30/180Hz 相位锁定 + Pipe RPC + 兜底急停)"]
        CTRL3["single_arm / dual_arm + core/trajectory.py (N-DOF 安全投影 / DAgger 6态)"]
        HW3["robots/panthera/ (Follower CAN 1 + Leader CAN 2 + preflight + MotorFeedback)"]

        LOOP3 -->|"Action Chunk (H x D)"| CTRL3
        CTRL3 -->|"状态快照 / 遥测事件"| LOOP3
        CTRL3 -->|"30/180Hz 单步目标 (q, v, MIT tau)"| HW3
        HW3 -->|"电机实时反馈 (q, v, tau, fault)"| CTRL3
    end

    PCLI2 -->|"ZMQ: 单帧 + qpos + RTC (ipc SHM / tcp JPEG)"| ZMQS
    ZMQS -->|"ZMQ: Action Chunk (H x D)"| PCLI2

    RUN2 <-->|"Pipe: 动作块 / reserve / mode RPC"| LOOP3
    LOOP3 -->|"SHM: 30Hz 状态快照 (qpos / vel / cursor / mode)"| RUN2
    LOOP3 -->|"Queue: 30Hz 逐拍执行遥测"| REC2
    LOOP3 -.->|"ErrPipe: 统一故障异常 (FAULT / STOPPED)"| RUN2
```

</details>

---

## 3. Config 配置系统设计（`base/` + `model/` + `local/` 三层继承与完全展开落盘）

### 3.1 目录分工与正交组合原则

- **`deploy/configs/base/`（入 Git · 跨机器通用基座）**：分别存放 `robot.yaml`、`cameras.yaml`、`trajectory.yaml`、`policy.yaml`、`dagger.yaml`。不含机器独有信息（使用 `${ROOT}/../Panthera-HT_SDK`、`YOUR_HEAD_CAMERA_SERIAL` / `YOUR_WRIST_CAMERA_SERIAL` 等占位值），每个文件直接写该段平铺字段。
- **`deploy/configs/model/`（入 Git · 模型配置模板）**：按模型与运行模式组织（`pi05_sync.yaml`、`pi05_async.yaml`、`pi05_async_kernel.yaml`、`pi05_dagger.yaml`、`lingbot_v2_sync.yaml`、`lingbot_v2_async.yaml`）。每块第一行写 `base: ../base/{robot,cameras,trajectory,policy,dagger}.yaml`，只覆写模型推荐参数，所有外部权重/统计/分词器路径统一为 `path/to/xxx`。
- **`deploy/configs/local/`（`.gitignore` 忽略 · 机器专属配置）**：由 `model/` 模板直接复制而来（与 `model/` 同级，因此 `base: ../base/*.yaml` 无需修改），只需将 `path/to/xxx` 替换为本机路径并填入本机相机序列号 / 曝光参数等；保留 `.gitkeep` 维持空目录。
- **任意顶层段统一支持 `base`**：无特例分支；旧单文件配置继续原生兼容。

### 3.2 YAML 写法规范

**`deploy/configs/base/robot.yaml`**（从臂唯一配置源，按 `motion` / `homing` / `gripper` / `calibration` / `mit` / `driver` 归类）
```yaml
type: panthera
simulated: false
control_hz: 30
control_mode: pos_vel
servo_hz: 180
feedback_timeout_s: 0.5

motion:
  command_velocity: 0.3
  command_acceleration: 1.5
  action_smoothing: acceleration
  max_joint_step: 0.04
  max_target_jump: 1.75
  max_tracking_error: 0.35

homing:
  on_exit: true
  velocity: 0.3
  timeout_s: 45
  tolerance: 0.03

gripper:
  closed: 0.0
  open: 1.6
  open_on_start: true
  max_step: 0.05

calibration:
  joint_signs: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
  joint_offsets: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

mit:
  kp: [10.0, 21.0, 21.0, 16.0, 13.0, 2.0]
  kd: [1.0, 2.0, 2.0, 0.9, 0.8, 0.15]
  gripper_kp: 4.0
  gripper_kd: 0.4
  gripper_torque: 0.5
  gravity_torque_limit: [15.0, 30.0, 30.0, 15.0, 5.0, 5.0]
  friction_coulomb: [0.04, 0.01, 0.12, 0.01, 0.04, 0.04]
  friction_viscous: [0.01, 0.01, 0.05, 0.01, 0.02, 0.02]
  friction_vel_threshold: 0.06

driver:
  sdk_root: ${ROOT}/../Panthera-HT_SDK
  robot_config: ${SDK_ROOT}/panthera_python/robot_param/Follower.yaml
  motor_timeout_ms: 500
  max_torque: [21.0, 36.0, 36.0, 21.0, 10.0, 10.0]
  gripper_torque: 0.5
  gripper_velocity: 0.5
```

**`deploy/configs/base/cameras.yaml`**（RealSense 传感器参数直接平铺在每路流下）
```yaml
max_skew_s: 0.08
max_age_s: 0.25
streams:
  cam_high:
    backend: realsense
    width: 640
    height: 480
    fps: 30
    timeout_ms: 1000
    warmup_frames: 15
    serial: 'YOUR_HEAD_CAMERA_SERIAL'
    exposure: null
    gain: null
    white_balance: null
    power_line_frequency: null
  cam_left_wrist:
    backend: realsense
    width: 640
    height: 480
    fps: 30
    timeout_ms: 1000
    warmup_frames: 15
    serial: 'YOUR_WRIST_CAMERA_SERIAL'
    exposure: null
    gain: null
    white_balance: null
    power_line_frequency: null
```

**`deploy/configs/model/pi05_async.yaml`**（模型模板；复制到 `deploy/configs/local/` 后替换为本机路径与相机序列号）
```yaml
robot:
  base: ../base/robot.yaml
  control_mode: mit_all
  homing:
    tolerance: 0.08

cameras:
  base: ../base/cameras.yaml
  # 复制到 local/ 后在此填入本机序列号与曝光参数：
  # streams:
  #   cam_high: {serial: 'YOUR_HEAD_CAMERA_SERIAL'}
  #   cam_left_wrist: {serial: 'YOUR_WRIST_CAMERA_SERIAL'}

trajectory:
  base: ../base/trajectory.yaml
  inference_mode: async
  rtc_method: prefix
  rtc_initial_delay_s: 0.25

policy:
  base: ../base/policy.yaml
  model: PI05FlowMatching
  model_config: ${ROOT}/configs/pi05/pi05_paligemma_panthera_inference.py
  checkpoint: path/to/pi05_checkpoint/model.safetensors
  statistics: path/to/dataset_statistics.json
  tokenizer_root: path/to/pi05_tokenizer

recorder:
  log_root: ${ROOT}/deploy/runs/pi05

session:
  instruction: Pick the white cylindrical bottle up and set it onto the pad
  state_source: previous-target
  seed: 7
  max_steps: 1000
```

### 3.3 加载优先级、合并语义与展开落盘保证

![Config 三层继承与完全展开落盘流程图](./assets/deploy_config_pipeline.svg)

**覆盖优先级（低 → 高）**：
1. Dataclass 默认值
2. 段内 `base` 文件（相对**声明它的 YAML 所在目录**解析 `current_file.parent / base`，不依赖 CWD；支持多级链式继承与循环引用检测）
3. `local/*.yaml` 该段内的局部覆盖字段
4. 环境变量（`POLICY_ENDPOINT`, `INFERENCE_MODE`, `RTC_METHOD`, `RTC_DELAY_STEPS`, `RTC_USE_VJP`, `SDK_ROOT`）
5. CLI `--set section.key=val`（支持 `--set trajectory.base=../base/trajectory_sync.yaml` 临时切换整段 base）

**合并语义（`_deep_merge`）**：
- **标量与列表**（`control_hz`, `mit.kp`, `max_torque`）：子配置整体替换父配置；
- **嵌套字典**（`mit`, `cameras.streams` 及插件自定义 dict 字段）：递归按 key 深度合并（在 `cameras.streams` 中显式写 `cam_xxx: null` 可删除从 `base` 继承的某路相机）。

**Rollout 保存配置完全展开（绝不含 `base`）**：
- `_resolve_section()` 在递归加载与合并阶段立即 `pop('base', None)`；
- `DeployConfig` 及全部 7 个子 dataclass **均不定义 `base` 字段**；
- `Recorder` 落盘 `parameters.json` 时写入经过 `base 展开 + 环境变量/--set 覆写 + 路径变量展开 + 全量校验` 后的完整 `DeployConfig.to_dict()`；
- `deploy/tests/test_config.py` 对展开后的字典和 `parameters.json` 做递归键检查硬断言：**不允许存在任何名为 `'base'` 的键**；
- `DeployConfig.load_policy()` 在 GPU 端只展开并校验 `policy` 段的 `base` 与 `PolicyAdapter`，不依赖机械臂 SDK 文件。

---

## 4. 核心类与 Protocol 设计（对应三进程数据流图）

设计原则：**`Protocol` + 组合（Composition）+ 不可变 `dataclass`**，零深继承、零循环依赖、支持无硬件纯单测。

### 4.1 跨模块数据契约（`deploy/core/types.py`）

| 数据流向 | 契约类 | 核心字段 |
| :--- | :--- | :--- |
| 机型维度基座 | `RobotSpec` | `robot_type`, `arm_dof`, `gripper_dof`, `joint_names`（`total_dof` 动态推导） |
| 关节软/硬限位 | `JointLimits` | `lower (total_dof,)`, `upper (total_dof,)`, `intersection(*limits)` |
| 统一 MIT 补偿参数 | `MITParams` | `kp`, `kd`, `gripper_kp/kd/torque`, `gravity_torque_limit`, `friction_*` |
| 单帧 RGB 图像 | `CameraFrame` | `key`, `rgb (H×W×3 uint8, writeable=False)`, `meta` |
| 预测动作块 | `ActionChunk` | `actions (H×D float64)`, `request_id`, `rtc_method` |
| 电机单步反馈 | `ArmState` | `q (D,)`, `v (D,)`, `tau (D,)` |
| SHM 实时快照 | `ControlSnapshot` | `measured`, `last_target`, `velocity`, `cursor`, `remaining`, `health`, `control_mode`, `step`, ... |

### 4.2 进程 1 部署启动器类图（`deploy/policies/` + `deploy/core/serve.py`）

```mermaid
classDiagram
    class PolicyAdapter {
        <<protocol>>
        +tuple model_names
        +default_options() dict
        +resolve_options(data, variables, env, overridden) void
        +validate(policy_cfg, trajectory_cfg) void
        +serve_overrides(policy_cfg) tuple
    }
    class PolicyRegistry {
        -dict _adapters
        +register(adapter) void
        +get(model_name) PolicyAdapter
    }
    class PI05Adapter
    class LingBotAdapter
    class ServeLauncher {
        +policy_overrides(policy_cfg) tuple
        +build_command(policy_cfg, executable, device, bind_host) tuple
        +exec_server(policy_cfg, device) void
    }

    PolicyAdapter <|.. PI05Adapter
    PolicyAdapter <|.. LingBotAdapter
    PolicyRegistry o-- PolicyAdapter : registers
    ServeLauncher --> PolicyRegistry
```

### 4.3 进程 2：Runner 主进程类图（`deploy/core/` + `deploy/cameras/`）

```mermaid
classDiagram
    class SessionRunner {
        -DeployConfig config
        -RobotProcess robot
        -CameraHub cameras
        -PolicyClient client
        -InferenceScheduler scheduler
        -SessionHook hook
        +run(mode) void
        -_run_episode(recorder) str
    }

    class SessionHook {
        <<protocol>>
        +on_episode_start(mode, directory, robot) void
        +poll_control(status, robot, client) str
        +select_policy_state(status, target, measured) ndarray
        +on_policy_timeout(robot) void
        +on_episode_end(event, robot, client, recorder) bool
    }
    class RolloutHook
    class CollectionHook {
        -InputTrigger trigger
        -str _last_mode
    }

    class InferenceScheduler {
        -DelayBudget budget
        -JointMapping mapping
        -PendingRequest pending
        -int chunk
        -int due
        -int prefill_age
        +reset() void
        +tick(status, cameras, robot, client, recorder, hook) void
        +cancel(client) void
    }

    class PolicyClient {
        -tuple image_keys
        -int action_dim
        -PayloadCodec codec
        +get_status(timeout_s) dict
        +warmup(dummy_obs, runs, rtc, prefill_interval) list
        +submit(obs, rtc, seed, reuse_prefill) int
        +poll(timeout_s) ActionChunk
        +cancel_pending() void
        +close() void
    }

    class CameraHub {
        -dict streams
        +tuple camera_keys
        +Callable on_frame
        +read_latest(max_age_s) tuple
        +health() void
        +close() void
    }
    class CameraStream {
        <<protocol>>
        +start() void
        +read_frame(timeout_ms) CameraFrame
        +stop() void
    }
    class RealSenseStream
    class SimulatedStream

    class Recorder {
        -RecorderPolicy policy
        -dict writers
        +on_frame(key, rgb, meta) void
        +event(data) void
        +observation(chunk, obs) void
        +finish(mode, config, success, score) void
        +discard() void
        +close() void
    }
    class H264VideoWriter {
        +write(rgb) void
        +abort() void
        +close() void
    }

    class InputTrigger {
        <<protocol>>
        +start() void
        +poll(step, mode) str
        +paused() ContextManager
        +close() void
    }

    SessionRunner --> SessionHook
    SessionRunner --> InferenceScheduler
    SessionRunner --> PolicyClient
    SessionRunner --> CameraHub
    SessionRunner --> Recorder
    SessionHook <|.. RolloutHook
    SessionHook <|.. CollectionHook
    CollectionHook --> InputTrigger
    CameraHub *-- CameraStream : owns N
    CameraStream <|.. RealSenseStream
    CameraStream <|.. SimulatedStream
    Recorder *-- H264VideoWriter : owns N
```

### 4.4 进程 3：实时控制进程与硬件适配类图（`deploy/control/` + `deploy/robots/`）

```mermaid
classDiagram
    class RobotProcess {
        <<Parent Proxy in P2>>
        -Process process
        -SharedStateBuffer shm
        -Connection pipe
        -Queue events
        -Connection error_pipe
        +snapshot() ControlSnapshot
        +drain_events() Iterator
        +reserve(duration) tuple
        +submit(reservation, actions, limit) bool
        +begin_episode(mode) void
        +set_mode(event) void
        +hold() int
        +home() void
        +open_gripper() void
        +close(return_to_zero) void
    }

    class SharedStateBuffer {
        -SharedMemory memory
        -Lock lock
        -dtype dtype
        +read() ControlSnapshot
        +write(snapshot) void
        +close(unlink) void
    }

    class ControlLoop {
        <<Spawned Process P3>>
        -ArmController controller
        -SharedStateBuffer shm
        -Connection pipe
        -Queue events
        -Connection error_pipe
        +run() void
    }

    class ArmController {
        <<protocol>>
        +int servo_hz
        +int control_hz
        +bool needs_substep_feedback
        +start() void
        +poll_feedback(is_control_tick) bool
        +on_stale_feedback(is_control_tick) void
        +step_control(now_ns) StepOutput
        +step_servo(sub_index, divisor) void
        +handle_rpc(op, args, now_ns, next_tick) RpcOutcome
        +stop() void
    }

    class SingleArmController {
        -FollowerBackend follower
        -TrajectoryBuffer buffer
        -SafetyProjector safety
        -MITParams mit
    }

    class DualArmController {
        -FollowerBackend follower
        -LeaderBackend leader
        -DualControlFSM fsm
        -TrajectoryBuffer buffer
        -TeleopProjector teleop
        -MITParams mit
    }

    class TrajectoryBuffer {
        -SafetyProjector projector
        -JointMapping mapping
        +reserve(now_ns, prefix_s) Reservation
        +install(reservation, actions, q, v, next_tick, limit) bool
        +step(now_ns, q, v, measured) tuple
        +clear() void
    }

    class RobotAdapter {
        <<protocol>>
        +str robot_type
        +spec(robot_cfg) RobotSpec
        +validate(robot_cfg, dagger_cfg) void
        +load_limits(robot_cfg, dagger_cfg) JointLimits
        +preflight(robot_cfg, dagger_cfg) void
        +create_follower(robot_cfg, dry_run) FollowerBackend
        +create_leader(robot_cfg, dagger_cfg, dry_run) LeaderBackend
    }

    class FollowerBackend {
        <<protocol>>
        +start() void
        +feedback(last_target) ArmState
        +send_pos_vel(q, v, homing) void
        +send_mit(q, v, mit) void
        +stop() void
    }
    class LeaderBackend {
        <<protocol>>
        +bool active
        +start() void
        +feedback() ArmState
        +send_impedance(q, kp, kd, tau_ff) void
        +send_gravity_comp(v, gripper_tau) void
        +hold_here() void
        +stop() void
    }

    class PantheraAdapter
    class PantheraFollowerDriver
    class PantheraLeaderDriver
    class MotorFeedback {
        +read(sdk_robot) list
    }

    RobotProcess --> SharedStateBuffer
    RobotProcess ..> ControlLoop : spawn
    ControlLoop --> SharedStateBuffer
    ControlLoop --> ArmController
    ArmController <|.. SingleArmController
    ArmController <|.. DualArmController
    SingleArmController --> TrajectoryBuffer
    SingleArmController --> FollowerBackend
    DualArmController --> TrajectoryBuffer
    DualArmController --> FollowerBackend
    DualArmController --> LeaderBackend
    RobotAdapter <|.. PantheraAdapter
    PantheraAdapter ..> PantheraFollowerDriver : creates
    PantheraAdapter ..> PantheraLeaderDriver : creates
    FollowerBackend <|.. PantheraFollowerDriver
    LeaderBackend <|.. PantheraLeaderDriver
    PantheraFollowerDriver --> MotorFeedback
    PantheraLeaderDriver --> MotorFeedback
```

### 4.5 端到端会话编排与单回合闭环流程图

![端到端会话编排与单回合实时闭环流程图](./assets/deploy_session_flow.svg)

<details>
<summary>展开查看 Mermaid 时序图源码</summary>

```mermaid
sequenceDiagram
    participant CLI as panthera.sh / CLI
    participant Cfg as core/config.py
    participant Run as SessionRunner + Scheduler
    participant Cli as PolicyClient (ZMQ)
    participant Cam as CameraHub (N 路)
    participant Rec as Recorder
    participant Rob as RobotProcess (P3)

    CLI->>Cfg: DeployConfig.load(local.yaml, --set)
    Cfg->>Cfg: 按段递归展开 ../base/*.yaml 并剥离 base
    Cfg->>Cfg: 委托 PolicyAdapter / RobotAdapter / Camera 校验
    Cfg-->>Run: 完全展开的 DeployConfig (无 base)

    opt mode != teleop
        Run->>Cli: PolicyClient(policy, image_keys, action_dim) + warmup()
    end
    Run->>Cam: CameraHub(cameras) [N 路预热同步]
    Run->>Rob: RobotProcess(config, dry_run) [spawn ControlLoop]

    loop 多回合循环 (Rollout / DAgger / Teleop)
        Run->>Rec: Recorder(dir, camera_keys, policy, parameters=config.to_dict())
        Note over Rec: parameters.json 保存完全展开配置 (绝不含 base)
        Run->>Cam: cameras.on_frame = recorder.on_frame

        loop 单回合主循环
            Run->>Rob: drain_events() -> recorder.event()
            Run->>Rob: snapshot() [读 SHM qpos/mode]
            Run->>Run: hook.poll_control(status)
            alt 触发推理 (ready)
                Run->>Cam: read_latest() [N 路同步单帧 RGB]
                Run->>Rob: reserve(budget_s) [Pipe RPC]
                Run->>Cli: submit(单帧 + qpos + RTC) [ZMQ]
            else 收到预测结果
                Cli-->>Run: Action Chunk (H x D)
                Run->>Rob: submit(reservation, actions) [Pipe RPC]
            end
        end

        Run->>Rob: protected_cleanup: hold() / home()
        Run->>Rec: 排空遥测 -> finish() / discard() -> close()
    end
    Run->>Rob: close(return_to_zero=False)
```

</details>

---

## 5. 新旧模块映射与三大扩展成本

| 原 `deploy/panthera/` 文件 | 重构后归属 | 说明 |
| :--- | :--- | :--- |
| `config.py` | `core/config.py` + `policies/*.py` + `robots/panthera/adapter.py` | 支持 `base/` + `local/` 展开与委托校验，消除对 `leader` 的循环导入 |
| `serve.py` | `core/serve.py` + `policies/*.py` | 消除 `if model == ...` 特判 |
| `trajectory.py` | `core/trajectory.py` + `core/types.py` | 6/7 维参数化为 `arm_dof` / `gripper_dof` |
| `policy_client.py` | `core/policy_client.py` | 动态 `image_keys` 与 `action_dim` |
| `cameras.py` | `cameras/{base,manager,realsense,simulated}.py` | 任意 N 路异构相机流 + RealSense 手动传感器控制 |
| `recorder.py` | `core/recorder.py` | 显式 `RecorderPolicy`，去掉 `self.dual` |
| `trigger.py` | `core/trigger.py` | 原样迁入 `core/` |
| `leader.py` | `core/types.py` + `robots/panthera/{feedback,leader}.py` | `JointLimits`/`MotorFeedback` 归位 |
| `robot.py` | `control/{ipc,loop,process,single_arm}.py` + `robots/panthera/{preflight,follower}.py` | 5 层职责拆解；`_advance_tick` 迁入 `control/loop.py` |
| `dual_control.py` | `control/dual_arm.py` + 复用 `control/loop.py` | 删除重复循环，只保留纯状态机 |
| `runner.py` | `core/runner.py` + `core/scheduler.py` | 合并单/双臂外壳，独立调度核 |
| `deploy/panthera/*.py` | 已整体删除 | 原内部模块均已迁至 `core/`、`control/`、`cameras/`、`policies/`、`robots/panthera/`；外部 `scripts/benchmark_panthera_pi05.py`、`test/test_runners/test_panthera_serving.py` 与 `panthera.sh` 已切换至新模块路径 |

---

## 6. 分阶段实施路线与验收标准

每阶段保持全量测试绿灯，`fluxvla/` 与 `configs/` 保持零改动：

| 阶段 | 核心交付 | 验收标准 |
| :--- | :--- | :--- |
| **Phase 1: 底层原语与 N-DOF 轨迹核** | 新建 `core/types.py`、`core/trajectory.py`（N-DOF 参数化）。 | `pytest -q deploy/tests/test_trajectory.py` 全绿；新增 7-DOF / 14-DOF 轨迹单测。 |
| **Phase 2: `base/`+`model/`+`local/` 配置、策略与多相机插件化** | 新建 `core/config.py`（按段 `base` 展开 + 深合并 + 剥离 `base`）、`policies/{base,pi05,lingbot}.py`、`cameras/{base,manager,realsense,simulated}.py`、`core/policy_client.py`、`core/serve.py`；新增 `deploy/configs/{base,model,local}/`。 | `test_config.py`、`test_session.py`、`test/test_runners/test_panthera_serving.py` 全绿；断言展开配置与 `parameters.json` **绝不含 `base`**、循环 `base` 报错、1/3 路相机与 mock 策略注册通过。 |
| **Phase 3: 控制框架与 Panthera 驱动解耦** | 拆分 `robots/panthera/{adapter,preflight,feedback,follower,leader}.py`；新建 `control/{ipc,loop,process,single_arm,dual_arm}.py`，合并单双臂实时控制循环（保留 `_advance_tick`）与 `error_pipe`。 | `test_devices.py`、`test_dagger.py` 全绿；AST 检查确认零循环导入、零 `torch`/`fluxvla` 导入。 |
| **Phase 4: 会话编排、录像与离线工具解耦** | 拆分 `core/scheduler.py`、`core/runner.py`、`core/recorder.py`、`core/trigger.py`；升级 `deploy/tools/{replay_action_smoothing,export_dagger_dataset,bench_dual_arm}.py` 动态读取展开后的 `parameters.json`；删除旧 `deploy/panthera/` 并迁移两处外部 import。 | 全量 `pytest -q deploy/tests`、`test/test_datasets/test_panthera_dagger_export.py`、`test/test_runners/test_panthera_serving.py` 全绿；`panthera.sh check` 遍历 `deploy/configs/{model,local}/*.yaml` 全通过。 |
| **Phase 5: 闭环验收与范围核查** | 模拟闭环验证 `dry-run` / `teleop --dry-run` / `dagger --dry-run`，检查落盘 `parameters.json` 不含 `base` 且字段完整。 | 全套单测 100% 通过，`fluxvla/` 与 `configs/` 保持零改动。 |
