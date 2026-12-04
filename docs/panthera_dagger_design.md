# Panthera 单臂主从接管（HG-DAgger）实现方案（修订版 v2）

本文档定义在现有 `deploy/`（`deploy/panthera/` 运行时模块 + `deploy/scripts/panthera.sh` 入口 + `deploy/configs/` 配置）基础上，使用**第二条同构有源 Panthera-HT 主臂**实现纯遥操作采集（`teleop`）与策略执行中人工接管（`dagger`）的方案。

v2 相对 v1 的关键修订：

1. 训练标签改为**命令意图**（人工段 = 主臂位置，策略段 = 策略原始目标），与原示教数据语义一致；`applied` 仅用于分析。
2. 人工跟随使用只截断的独立投影路径。主从偏差持续超限进入 `HOLD`，从臂关节跟踪误差超限进入 `FAULT`。
3. 接管对齐改为**主臂对齐从臂**，从臂在切换过程中不做任何意外运动。
4. 主臂在力矩模式下**必须启用短电机超时**。
5. 伺服频率由实测决定；触发器改用 `evdev` 独占读取踏板；新增“握住即接管”（可选）。
6. 新增**纯遥操作模式**作为接入策略前的数据一致性验收关口。

---

## 1. 已核实的事实

### 1.1 原示教数据语义（LeRobot Panthera 插件）
来源：`Panthera-HT_lerobot/Panthera-HT_robot_lerobot/src/lerobot_robot_panthera/{panthera_leader.py, panthera_follower.py}` 与 LeRobot 数据集 `meta/info.json`（参考副本放在 Deploy `/tmp/panthera_lerobot_ref/`）。

| 项 | 事实 |
| :--- | :--- |
| 帧率 | 30 fps |
| `action` | **主臂关节位置**：`joint1.pos … joint6.pos`（rad）+ `gripper.pos`（主臂夹爪原始弧度），绝对值 |
| `observation.state` | **从臂实测位置**，同名同单位 |
| 主臂 | 后台 200 Hz 重力 + 摩擦补偿循环，`get_action()` 读取最新主臂位置 |
| 从臂 | `send_action()` 以 MIT 阻抗 `pos_vel_tqe_kp_kd(target, 0, tau_gravity, kp, kd)` 跟随主臂，无速度/加速度限幅 |
| 采集顺序 | 每帧先读观测（从臂状态 + 相机），再读主臂动作 |
| 下游 | PI0.5 Panthera checkpoint 将动作转为 6 维关节增量 + `[0,1]` 夹爪（`configs/pi05/pi05_paligemma_panthera_inference.py`，`delta_action_mask=[True]*6+[False]`），转换发生在训练数据流程中 |

结论：DAgger 导出的数据必须保持**绝对值、SDK 原始单位、主臂语义**，由现有训练流程做增量与归一化，导出阶段不做转换。

### 1.2 硬件与环境
* `Leader.yaml` 用 `serial_id: 2`，`Follower.yaml` 用 `serial_id: 1`，均为 `/dev/ttyACM*`；Deploy 当前接有 **7 个** `/dev/ttyACM*`，按排序索引选口存在错配风险。
* 关节限位：Follower 下限 `[-2.7, -0.2, -0.2, -2.1, -1.7, -2.7]`，Leader 下限 `[-2.7, -0.1, -0.1, -2.1, -1.7, -2.7]`，双臂运行取交集。
* `6dof_Panthera_params_leader.yaml`：`motor_timeout_ms: 0`（不超时）、`exit_motor_brake_flag: true`（退出后电机放松可自由转动）。
* Deploy 环境：`panthera` 环境无 `pandas/pyarrow/lerobot/evdev`；`fluxvla` 环境有 `pandas/pyarrow`，无 `lerobot/evdev`；用户不在 `input` 组。

### 1.3 现有 `deploy/panthera/` 中与人工跟随冲突的行为
* `guard_target()` 对越限位、目标跳变 `> max_target_jump`、跟踪误差 `> max_tracking_error` **直接抛异常**；
* `acceleration_step()` 在期望值越限时抛异常；
* `validate_committed_target()` 对跟踪误差抛异常；
* 未单独配置时，单步上限为 `min(max_joint_step, command_velocity / control_hz)`，即约 0.3 rad/s。

主臂在零刚度下很容易被推出软件限位或快速移动，直接复用会频繁 `FAULT`。

---

## 2. 设计原则

1. **双臂同进程（`RobotProcess`）**，保持 3 进程拓扑；控制源切换、下发与记录在同一控制拍原子完成。（LeRobot 插件已在单进程内同时驱动主从臂，可行性已验证。）
2. **主臂高频、从臂 30 Hz**：主臂补偿循环以 `servo_hz`（30 的整数倍，默认 180，最终以实测为准）运行；从臂读取/下发、`TrajectoryBuffer` 推进与遥测保持 30 Hz。
3. **从臂每一拍都受安全约束**，但人工模式使用“只截断”的投影；从臂关节跟踪误差超限、电机故障、反馈超时或 SDK 拒绝指令时，双臂立即停机并进入 `FAULT`。
4. **从臂在模式切换过程中不做意外运动**：对齐时移动主臂，从臂保持。
5. **标签语义与原示教数据一致**：命令意图为标签，`applied` 为分析字段。
6. **设备身份强校验**：按 USB sysfs 身份校验主从臂端口，不匹配拒绝启动。
7. **零 `torch` 依赖、完全向后兼容**：`dagger.enabled=false` 时 `check/dry-run/rollout` 行为不变。

---

## 3. 运行模式与状态机

### 3.1 运行模式（`deploy/scripts/panthera.sh`）

| 模式 | 说明 |
| :--- | :--- |
| `check / dry-run / rollout / serve` | 现有模式，行为不变 |
| `teleop` | **纯遥操作采集**：无策略，主臂直接驱动从臂，按 DAgger 记录格式落盘。用于手感调试与数据一致性验收 |
| `dagger` | 策略执行 + 人工接管 |

`teleop` 与 `dagger` 都支持 `--set robot.simulated=true --set cameras.simulated=true --set dagger.leader_simulated=true` 离线运行，以及 `--dry-run`（从臂只读不发力，主臂按 `dagger.leader_active_in_dry_run` 决定是否主动）。

### 3.2 控制状态机

```mermaid
stateDiagram-v2
    [*] --> POLICY : dagger 回合开始
    [*] --> HUMAN_ENTRY : teleop 回合开始
    HUMAN_ENTRY --> ALIGNING
    POLICY --> ALIGNING : 接管请求（踏板 / 热键 / 握住检测）
    ALIGNING --> ARMED : 从臂停稳且六个关节均在对齐容差内（wait_for_leader_motion=true）
    ALIGNING --> HUMAN : 自动接管或 wait_for_leader_motion=false
    ALIGNING --> HOLD : 对齐超时
    ARMED --> HUMAN : 主臂关节/夹爪位移超阈值持续 armed_motion_time_s
    ARMED --> HANDING_BACK : 取消接管 / 交还请求（仅 dagger）
    ARMED --> HOLD : 回合结束 / Ctrl+C
    HUMAN --> HANDING_BACK : 交还请求（仅 dagger）
    HUMAN --> HOLD : 主从关节偏差持续超限
    HUMAN --> FAULT : 从臂关节跟踪误差超过 teleop_tracking_error
    POLICY --> FAULT : 从臂关节跟踪误差超过 max_tracking_error
    FAULT --> [*] : 双臂立即停机
    HOLD --> ALIGNING : 再次接管请求
    HANDING_BACK --> POLICY : 从臂停稳并安装 prefix_len=0 新块
    POLICY --> HOLD : 回合结束 / 超时 / Ctrl+C
    HUMAN --> HOLD : 回合结束 / Ctrl+C
    HOLD --> HOMING : 下一回合或正常退出
    HOMING --> [*] : 双臂到位后停机
```

| 状态 | 从臂 | 主臂 | 策略与记录 |
| :--- | :--- | :--- | :--- |
| `POLICY` | 执行 `TrajectoryBuffer`（`async + RTC`） | **软阻抗影子跟随**：MIT `pos_vel_tqe_kp_kd(target, 0, tau_gra + tau_fric, shadow_kp, shadow_kd)`，目标为从臂已下发目标（截至主臂限位），按 `shadow_velocity` 限速；刚度低，人手可轻松推动 | 正常推理；`action_source=policy` |
| `ALIGNING` | 清空 `TrajectoryBuffer` 并制动到零速保持 | 以增强阻抗（`align_kp_scale × shadow_kp/kd`）按 `align_velocity` 移动到从臂当前位姿，抑制大臂前探重力静差 | 取消在途推理；`action_source=aligning`（导出默认排除）；超时切 `HOLD` 并输出各关节 `L-F` 偏差与按空格重连提示 |
| `ARMED` | 保持零速不动 | 以轻刚度阻抗（`armed_kp_scale × shadow_kp/kd` + 重力/摩擦补偿）锁在对齐锚点，脱手防下垂；在 180 Hz 伺服环检测到关节/夹爪位移超阈值并持续 `armed_motion_time_s` 后当拍切入 `HUMAN` 并释放阻抗 | 暂停推理；`action_source=armed`, `is_intervention=false`（导出自动排除）；`dagger` 下再次触发可直接交还 `POLICY` |
| `HUMAN` | 目标 = 主臂实测（截至限位交集）→ **人工投影**（只截断，`teleop_velocity / teleop_acceleration`）→ 下发 | 零刚度重力 + 摩擦补偿（`kp=kd=0`）+ 夹爪 MIT 弹簧（复用 `5_teleop_control.py` 参数） | 暂停推理；`action_source=human`, `is_intervention=true` |
| `HANDING_BACK` | 制动到零速保持 | 软阻抗保持在从臂位姿 | 停稳后用最新观测提交 `prefix_len=0` 推理；新块安装后回 `POLICY`；`action_source=braking`（导出默认排除） |
| `HOLD` | 保持当前目标 | 软阻抗保持在从臂位姿 | 显示原因（偏差超限 / 对齐超时 / 回合结束）；`action_source=hold` |
| `HOMING` | 按配置平滑回零或制动后保持原位 | 使用与从臂一致的 `return_zero_velocity` 与 `command_acceleration` 加速度平滑回零，并在双臂同时回零时按行程比例同步速度、同步到位 | 停止录制 |

### 3.3 接管、跟踪与停机规则

* **接管对齐**：从臂制动到零速后，主从两臂六个关节的最大实测偏差不超过 `align_tolerance_rad` 即可进入 HUMAN。夹爪独立跟随，人工首拍及后续各拍的夹爪命令变化均不超过 `max_gripper_step` 原始弧度。
* **主从偏差**：`max|q_leader[:6] - q_follower_target[:6]| > divergence_limit_rad` 持续 `divergence_time_s` → `HOLD` 并提示（再次接管会重新对齐）。
* **从臂关节跟踪误差**：用从臂同拍实测的前六维检查上拍和本拍的命令，策略段阈值为 `max_tracking_error`，人工段阈值为 `teleop_tracking_error`。任一关节超限即 `FAULT`，本拍不再下发，双臂立即停机并透传异常。夹爪与物体接触产生的位置差不参与该判定。安装策略块时发现非法预测仍进入 `HOLD policy_target`。
* **正常关闭**（含 Ctrl+C）：从臂先制动，按 `return_to_zero_on_exit` 回零或保持停稳位置。主动主臂始终回到 `leader_rest_pose`，待命令到位且实测在容差内持续 200 ms 后停机。显式配置为只读的 dry-run 主臂保持无驱动；故障停机直接执行双臂 `stop()`。
* **硬件故障**（任一臂电机故障位、反馈超时 `> 0.5 s`、SDK 拒绝指令）→ 双臂同时停机，`FAULT`。
* 人工投影器：期望值先截到双臂限位交集，再做速度/加速度截断；**绝不因期望值越界抛异常**。

### 3.4 握住即接管（可选，`dagger.auto_takeover=false` 默认）
`POLICY` 下若 `max|q_leader_measured - q_leader_shadow_target| > grab_threshold_rad` 持续 `grab_time_s`，自动发起接管。

---

## 4. 模块改造清单

### 4.1 `deploy/panthera/config.py`
新增可选段 `dagger: DaggerConfig`（缺省 `enabled=false`，现有 5 份 YAML 无需修改）：

| 字段 | 默认 | 说明 |
| :--- | :--- | :--- |
| `enabled` | `false` | |
| `leader_config` | `${SDK_ROOT}/panthera_python/robot_param/Leader.yaml` | |
| `leader_simulated` | `false` | 纯软件主臂 |
| `leader_active_in_dry_run` | `true` | dry-run 时主臂是否主动（手感测试） |
| `servo_hz` | `180` | 必须是 `robot.control_hz` 的整数倍 |
| `leader_motor_timeout_ms` | `150` | 主臂力矩模式电机超时，必须 `> 0` 且 `<= 500` |
| `leader_rest_pose` | `[0]*6` | 主臂停放位（需在主臂限位内且重力稳定） |
| `shadow_track` | `true` | |
| `shadow_velocity` | `0.5` | rad/s |
| `shadow_kp` / `shadow_kd` | `[4,8,8,4,3,0.5]` / `[0.4,0.8,0.8,0.4,0.3,0.05]` | 软阻抗 |
| `align_velocity` | `0.5` | 主臂对齐速度 |
| `align_tolerance_rad` | `0.05` | |
| `align_timeout_s` / `align_kp_scale` | `5.0` / `1.5` | 对齐超时与对齐阶段主臂阻抗放大系数（YAML 默认 `align_tolerance_rad=0.12`） |
| `wait_for_leader_motion` | `true` | 对齐完成后先进入 `ARMED` 等待主臂移动再开始 `HUMAN` 录制（`dagger` 与 `teleop` 均生效） |
| `armed_joint_threshold_rad` / `armed_gripper_threshold_rad` | `0.025` / `0.05` | `ARMED -> HUMAN` 关节/夹爪位移触发阈值（rad，180 Hz 伺服环检测） |
| `armed_motion_time_s` / `armed_kp_scale` | `0.02` / `0.5` | 180 Hz 位移去抖时长（s）与 `ARMED` 阶段主臂阻抗缩放系数（防下垂） |
| `teleop_velocity` / `teleop_acceleration` | `0.8` / `2.0` | 不得超过 SDK `velocity_limits` / `acceleration_limits` |
| `teleop_tracking_error` | `0.5` | |
| `divergence_limit_rad` / `divergence_time_s` | `0.3` / `0.5` | |
| `gravity_torque_limit` | `[15,30,30,15,5,5]` | 不得超过主臂 `max_torque` |
| `friction_coulomb` / `friction_viscous` / `friction_vel_threshold` | 同 `5_teleop_control.py` | |
| `gripper_spring_pos` / `gripper_spring_kp` / `gripper_spring_kd` | `1.5 / 0.2 / 0.02` | 主臂夹爪弹簧 |
| `auto_takeover` / `grab_threshold_rad` / `grab_time_s` | `false / 0.15 / 0.3` | |
| `trigger_backend` | `'keyboard'` | `keyboard \| evdev \| none`（测试用脚本化触发器单独注入） |
| `trigger_device` | `''` | evdev 设备路径，如 `/dev/input/by-id/…` |
| `trigger_mode` | `'toggle'` | `toggle \| hold` |
| `trigger_key` | `'space'` | |

`validate()`（仅 `enabled=true`）：两份 SDK YAML 的 `serial_id` 互异；限位交集非空且包含零位与 `leader_rest_pose`；`servo_hz % control_hz == 0`；各上限不超过 SDK 限值；`trigger_backend=evdev` 时 `trigger_device` 非空。

### 4.2 新增 `deploy/panthera/leader.py`
* `LeaderBackend` 接口：`start() / feedback() -> (q7, v7) / send_impedance(target7, kp, kd, tau_ff) / send_gravity_comp(v7) / hold_here() / stop()`。
* `SDKLeaderBackend`：延迟导入 `Panthera_lib`；`start()` 设置 `leader_motor_timeout_ms`；重力补偿 `clip(get_Gravity() + get_friction_compensation(...), ±gravity_torque_limit)`；逐电机时间戳看门狗；故障位检查。
* `SimulatedLeaderBackend`：确定性一阶动力学 + 可脚本化“人手”外部轨迹注入（测试用）。
* 双臂 `JointLimits` 交集工具。

### 4.3 新增 `deploy/panthera/trigger.py`
* `InputTrigger` 抽象：非阻塞产出 `takeover / handback / end_success / end_fail / discard / quit` 事件。
* `KeyboardTrigger`：termios 非阻塞读取；**回合末打标提示期间暂停**，避免与 `input()` 争抢；stdin 非 TTY 时禁用。
* `EvdevTrigger`：延迟导入 `evdev`，独占 `grab()` 指定设备；未安装或无权限时给出可操作的报错（udev 规则示例见第 6 节）。
* `ScriptedTrigger`：测试用，按时间或步数注入事件。

### 4.4 `deploy/panthera/trajectory.py`
* `TrajectoryBuffer` 点位扩展为 `(due_ns, q, v, requested_sdk)`，保存投影前的策略原始目标（`to_sdk(raw)`），供 `policy` 帧标签与 `deploy/tools/replay_action_smoothing.py` 的 `requested` 校验使用。
* 新增 `TeleopProjector`：截至限位交集 → 速度/加速度截断（复用 `braking_speed / acceleration_step` 的可行性保证），**只截断、不抛越界异常**；夹爪按 `max_gripper_step` 截断。

### 4.5 `deploy/panthera/robot.py`
* `preflight`：`dagger.enabled` 时同时校验两臂所需串口不冲突及 `fuser` 独占。
* `_STATE` 增加：`control_mode`、`leader_measured`(7)、`leader_target`(7)、`segment_id`、`hold_reason`（短码）。
* 控制循环：`servo_hz` 主循环；主臂每拍读取 + 下发；每 `servo_hz // control_hz` 拍执行一次从臂读取、状态机推进、从臂下发与 30 Hz 遥测事件。
* 新增命令：`set_mode(takeover | handback)`、`begin_episode(mode)`；模式实际生效拍由控制进程确定，写入共享内存与事件。
* 从臂关节跟踪误差超限或任一臂硬件故障时，双臂立即 `stop()` 并报告 `FAULT`。正常退出时主动主臂总是先停放，从臂按配置回零。
* 未启用 `dagger` 时代码路径与现状一致（现有 60 项测试必须全部通过）。

### 4.6 `deploy/panthera/runner.py` 与 `recorder.py`
* 新增 `teleop`、`dagger` 模式。`dagger`：`ALIGNING/ARMED/HUMAN/HOLD` 时 `cancel_pending()` 且不发起推理；`HANDING_BACK` 停稳后提交 `prefix_len=0`、`rtc=None` 推理。
* 回合结束键：`s` 成功（可选 1–5 分）/ `f` 失败 / `d` 丢弃 / `q` 退出；打标期间暂停键盘触发器。
* 每个 30 Hz 拍的 `command` 事件（`rollout.jsonl`）：

```json
{
  "event": "command", "step": 142, "segment_id": 2,
  "host_monotonic_ns": 1796123456789000,
  "action_source": "human", "is_intervention": true,
  "follower_measured_sdk": [7], "leader_measured_sdk": [7],
  "action_sdk": [7],
  "policy_requested_sdk": [7] | null,
  "applied_sdk": [7], "velocity_sdk": [6],
  "plan_version": 4, "hold_reason": null
}
```

`action_sdk` = 训练标签：`human` 帧取同拍主臂实测，`policy` 帧取 `policy_requested_sdk`，其它来源为 `null`。

* `episode_meta.json`：`episode_id / mode / instruction / policy_model / checkpoint_dir / success / score / total_steps / human_steps / intervention_ratio / segments[{segment_id, source, start_step, end_step}]`。
* `Recorder.discard()`：停止写线程后安全删除回合目录。

### 4.7 新增 `deploy/tools/export_dagger_dataset.py`（`fluxvla` 环境运行）
* 输入：一个或多个回合目录；输出：与 FluxVLA 现有数据读取代码兼容的 LeRobot 布局数据集（实现前需核对 `fluxvla/datasets` 支持的 LeRobot 版本与读取字段，不引入 `lerobot` 依赖）。
* 特征：`observation.state` / `action` 均为 7 维，名称 `joint1.pos … joint6.pos, gripper.pos`，SDK 原始单位绝对值；图像键可配置，默认 `observation.images.cam_high`、`observation.images.cam_left_wrist`；附加 `action_source`、`is_intervention`、`segment_id`、`success`、`applied_action`（若读取器不容忍额外列，则写入旁路 parquet）。
* 时间对齐：每拍取 `host_monotonic_ns <= 拍时刻` 且时延 `<= max_frame_age_s`（默认 0.05）的最近相机帧；超限帧剔除并计数。
* 导出模式：
  * `hg-dagger-sft`：`human` 段按 `segment_id` 切为独立子 episode（`>= min_segment_steps`，默认 15）；可选包含 `success=true` 的纯自主回合；**不跨断层拼接**。
  * `arm-awbc`：完整连续回合（排除 `aligning/armed/braking/hold` 帧但保留原始 `frame_index`），供 `scripts/compute_arm_awbc_progress.py` 使用。
* `teleop` 回合导出后，应与原 LeRobot 示教数据字段语义一致（第 6 阶段验收）。

### 4.8 新增 `deploy/tools/bench_dual_arm.py`（硬件摸底，人工执行）
* 默认**只读**：列出 `/dev/ttyACM*` 的 sysfs 身份（VID/PID/串号/物理路径）与 SDK `serial_id` 映射；测量两臂反馈读取与 `get_Gravity()` 的耗时和抖动（P50/P99），给出推荐 `servo_hz`。
* `--leader-gravity-comp` 显式开关才让主臂进入重力补偿（手感测试），默认时长有限并启用电机超时。

### 4.9 配置与文档
* 新增 `deploy/configs/openpi_panthera_15000_dagger.yaml`（基于 async 配置 + `dagger.enabled=true`）。
* 更新 `deploy/scripts/panthera.sh` 与 `README_zh-CN.md` 部署章节。

---

## 5. 测试要求（全部离线，禁止访问真实串口）
* 现有 `deploy/tests` 全部通过；`fluxvla` 环境的 serving 测试不受影响。
* `deploy/tests/test_dagger.py` 至少覆盖：
  1. 黄金轨迹 `POLICY → ALIGNING → HUMAN → HANDING_BACK → POLICY`：对齐期间从臂速度为零；切换首拍速度/加速度不超限；接管后迟到的旧策略块被拒；
  2. `human` 帧 `action_sdk` 等于同拍主臂实测，`policy` 帧等于 `policy_requested_sdk`，与 `applied_sdk` 区分；
  3. 主臂越限 / 快速运动：人工投影只截断不 `FAULT`；持续偏差进入 `HOLD`；
  4. 任一臂硬件故障双臂同时停机，原始异常透传；
  5. `teleop` 模式两回合 + 打标 `s/f/d`；`d` 删除目录；
  6. 对齐超时进入 `HOLD`；握住即接管（开启时）；
  7. 端口身份不匹配拒绝启动；配置校验（`servo_hz`、限位交集、超时、上限）；
  8. 零 `torch` 依赖（`leader.py`、`trigger.py` 纳入现有 AST + 子进程检查）。
* 导出工具测试：合成回合 → 导出 → 用 FluxVLA 现有数据读取代码加载 1 个 batch；分段不跨断层；时间对齐剔除。

---

## 6. 硬件安全与上线
1. **核实端口映射**：必要时可通过 `bench_dual_arm.py` 只读确认两臂串口映射与通信延时。
2. **踏板权限**：示例 udev 规则 `SUBSYSTEM=="input", ATTRS{idVendor}=="xxxx", ATTRS{idProduct}=="yyyy", MODE="0660", GROUP="plugdev"`（用户已在 `plugdev` 组），并在 `panthera` 环境安装 `evdev`。
3. **主臂停放**：`leader_rest_pose` 必须重力稳定；故障急停时操作者扶住主臂。
4. 两臂间距大于最大臂展，避免影子跟随或回零干涉。

---

## 7. 分阶段实施与验收

| 阶段 | 内容 | 验收 |
| :--- | :--- | :--- |
| **0 硬件摸底**（人工） | udev 固定端口；`bench_dual_arm.py` 只读测量；确认主臂超时与停放位 | 端口映射无误；按实测选定 `servo_hz` |
| **1 配置、主臂、触发器、轨迹扩展** | 4.1–4.4 | 单元测试通过；零 `torch` |
| **2 双臂控制进程 + `teleop` 模式** | 4.5、4.6（teleop 部分） | 模拟双臂 `teleop` 两回合通过；状态机测试通过 |
| **3 `dagger` 模式** | 4.6（dagger 部分）、示例配置 | 模拟双臂 + 本地 ZMQ 黄金轨迹通过 |
| **4 导出工具** | 4.7 | FluxVLA 读取冒烟通过 |
| **5 真机（人工）** | 主臂手感 → `teleop` dry-run → `teleop` 实采 → `dagger` 低速试采 | 回放切换前后曲线连续，零看门狗超时 |
| **6 数据一致性**（人工） | `teleop` 采集数据与原 LeRobot 示教逐字段对比 | 动作语义、单位、夹爪范围、帧率一致后再大规模采集 DAgger |

## 8. 实现状态

第 1–4 阶段的软件已实现。第 0、5、6 阶段须由现场人员执行。180 Hz 是配置默认值，实际时序、重力稳定停放位、主臂力感和真机数据一致性尚未验证。

| 范围 | 实际文件与行为 |
| --- | --- |
| 配置、输入与轨迹 | `deploy/panthera/{config,leader,trigger,trajectory}.py` 校验两份 SDK 参数、启用主臂超时、读取触发器、保存投影前意图并独立投影人工动作。 |
| 控制与采集 | `deploy/panthera/{robot,dual_control,runner,recorder}.py` 在控制子进程内切换模式、同步采样并制动回位。命令日志独立于相机写队列；元数据统计来自逐拍命令。 |
| 工具与入口 | `deploy/tools/{export_dagger_dataset,replay_action_smoothing,bench_dual_arm}.py`、`deploy/configs/openpi_panthera_15000_dagger.yaml`、`deploy/scripts/panthera.sh`、`README_zh-CN.md`。基准工具仅实现，未执行。 |
| 训练侧兼容 | `fluxvla/datasets/arm_dataset.py`、`scripts/compute_arm_awbc_progress.py`、`tools/arm_awbc/__init__.py` 允许无进度标签的推理，保持原始帧号，使离线读取避免训练模型的隐式 GPU 初始化。 |
| 离线验证 | `deploy/tests/{test_dagger,test_config,test_devices,test_session,test_trajectory,loopback}.py`、`test/test_datasets/test_panthera_dagger_export.py`、`test/test_runners/test_panthera_serving.py`。覆盖双臂模拟、脚本触发、实际 ZMQ、原有模式、读入训练 batch 和解码两路视频。 |

验收修订已用模拟双臂回归验证：

- 接管对齐和从臂跟踪检查均只看六个关节。夹爪滞后 0.3 rad 可正常对齐；抓取时夹爪停在 0.9 rad、人工命令为 0.2 rad，仍保持 HUMAN。
- 策略与人工关节跟踪越限均在本拍下发前触发 FAULT，双臂停机，`run()` 收到控制进程的异常。主从偏差持续超限仍进入 HOLD。不可 pickle 的故障通过 `RuntimeError(repr(原异常))` 回传，共享状态保留原始故障原因。
- 正常关闭和 KeyboardInterrupt 均先停放主动主臂，`return_to_zero_on_exit=false` 时从臂保持制动后的位置。测试在两个模拟后端的 `stop()` 中检查最终位姿与主臂稳定时间。

相对 v2 的实现细节与偏差：

- 双臂循环单列在 `dual_control.py`，由原 `RobotProcess` 启动，保持原有进程拓扑。切换期间有非零速度的拍记录为 `braking`，停稳后记录为 `aligning`；等待首次策略块或缓冲耗尽的拍也没有策略标签。RTC 保留前缀的点额外记录产生该点的策略块版本和块内索引，回放可逐点核验原始意图。
- 读取器同时兼容多种 LeRobot 元数据。导出使用 v2.1 的逐回合 parquet、视频和 JSONL 元数据，扩展列可直接读取。SFT 分段重新编号；ARM 的 `frame_index` 对应原始控制拍，`timestamp` 对应剔除无效帧后的视频。原 ARM 读取器在推理时强制要求 `progress`，现仅训练必须有该标签。进度脚本输出保留原始帧号，避免剔帧后的错误关联。
- 终端无法报告松键，键盘支持 toggle；hold 使用 evdev。按 q 或非交互回合自然结束时，未打标的 `success` 和 `score` 均为空；成功或失败可用结束键指定。
- 测试主机拒绝 TCP/IPC 绑定时，测试夹具采用同进程 ZMQ 传输；CPU serving 用轻量导入。GPU checkpoint 对照测试继续按原条件跳过。软件离线测试未打开串口或构造任一 SDK 后端。
