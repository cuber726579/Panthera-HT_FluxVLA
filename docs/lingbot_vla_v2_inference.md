# LingBot VLA V2 原生推理与验收

FluxVLA 可以在一个进程里从三路 RoboTwin 相机、14 维关节状态和指令预测 50 步绝对关节目标。推理使用 FluxVLA 内注册的 `LingBotVLAV2`，模型权重从官方 safetensors 索引所在目录逐片读取。单卡运行依赖 FluxVLA、Qwen3-VL-4B processor 文件、FlashAttention 2、Triton 和 RoboTwin 环境。运行时无需安装 LingBot 仓库或启动其策略服务。

## 运行

在安装了 RoboTwin 依赖和资产的 FluxVLA 环境中，从仓库根目录运行。`ROBOTWIN_ROOT` 应指向包含 `script/eval_policy.py` 的 RoboTwin 检出目录。将示例中的路径换成实际目录。

```bash
export ROBOTWIN_ROOT=/path/to/RoboTwin
export QWEN3VL_PATH=/path/to/Qwen3-VL-4B-Instruct-processor
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1
ckpt=/path/to/lingbot-vla-v2-6b-robotwin/checkpoints/global_step_50000/hf_ckpt

cfg=configs/lingbot_vla_v2/lingbot_vla_v2_robotwin_panthera_inference.py
bash scripts/eval.sh "$cfg" "$ckpt" \
  --cfg-options eval.task_list=lift_pot eval.num_trials_per_task=1
```

配置内置官方 RoboTwin 双臂归一化统计量，默认使用 FP32、10 次 Euler 更新、每块执行 50 步、MoE 的 Triton 后端。省略 `eval.task_list` 时评测下表三个任务。每项默认 100 回合。可通过 `eval.result_output_dir` 指定结果目录。使用相同的专家权重做 PyTorch 对照时，可以加上 `--cfg-options inference_model.moe_backend=torch`（已有 `--cfg-options` 时追加该键值即可）。两个后端均保留视觉注意力内的 BF16 FlashAttention 2。

## BF16 权重推理

用同一份配置通过命令行选项将模型权重和动作采样张量设为 BF16。位置编码、联合注意力、MoE 路由与归一化的统计量仍按上游实现使用 FP32。该配置默认关闭全局 autocast，直接从 runner 运行即可。

```bash
bash scripts/eval.sh "$cfg" "$ckpt" \
  --cfg-options eval.mixed_precision_dtype=bf16 eval.enable_model_dtype_cast=True \
  inference_model.compile_velocity=True \
  eval.task_list=lift_pot eval.num_trials_per_task=1
```

省略 `inference_model.compile_velocity=True` 即为 eager 模式。编译仅作用于每个动作块中重复 10 次的去噪计算，在新进程的首次请求中会有编译开销。

在 A100-SXM4-80GB 上，以同一条三相机观测、batch 1、3 次预热和 20 次计时测得以下结果。首次请求在权重加载完成后开始。进程峰值由 NVML 每 100 ms 采样。

| BF16 权重，50 步动作     |  首请求 | 端到端 P50 / P95 |  进程峰值 |
| ------------------------ | ------: | ---------------: | --------: |
| Triton MoE，eager        |  2.38 s |     640 / 651 ms | 12.40 GiB |
| Triton MoE，编译去噪函数 | 68.02 s |     249 / 251 ms | 12.44 GiB |
| PyTorch MoE，eager       |  3.22 s |   2720 / 2771 ms | 12.40 GiB |

用三个不同场景、相同噪声与官方 BF16 eager 对照，原生 eager 的前缀嵌入、位置编码、最后一组 DeepStack 特征和首步速度均逐元素一致。三组物理动作中，最大绝对误差为 0.01025；官方固定噪声重复运行测得最大差异为 0.01439。开启去噪编译后，对官方 eager 的最大动作误差为 0.01526。通过 FluxVLA 标准评测入口在 RoboTwin clean / unseen 上测试 `lift_pot`，Triton eager 与编译模式各成功 1/1 回合。每种模式只验证一个回合。

## Panthera 单臂 BF16 服务

Panthera 单臂评测的两个原生 ZMQ 入口都读取同一份配置，使用 BF16、同一套预处理和动作反归一化。下面以 30k 分片权重和固定 MoE 累加顺序为例。从 FluxVLA 仓库根目录执行，并将处理器和统计量指向与权重配套的文件。

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export QWEN3VL_PATH=/path/to/Qwen3-VL-4B-Instruct-processor
experiment=/path/to/panthera-expert-3k
export PANTHERA_NORM_STATS="$experiment/assets/panthera_norm_stats.json"
panthera_ckpt="$experiment/checkpoints/global_step_30000/hf_ckpt"
cfg=configs/lingbot_vla_v2/lingbot_vla_v2_robotwin_panthera_inference.py
```

单进程服务默认使用端口 5555，RoboTwin 策略选择 `transport: zmq`。

```bash
python -m fluxvla.engines.runners.serving.serve \
  --config "$cfg" --ckpt-path "$panthera_ckpt" --host 127.0.0.1 \
  --dataset-key inference --dtype bf16 --cfg-options inference_model.moe_backend=triton_ordered
```

分布式服务的客户端端口为 15555，worker 使用 15556。RoboTwin 策略选择 `transport: distributed_zmq`。单机示例中，每个可见 GPU 上的 worker 各加载一份完整权重。将 `NPROC_PER_NODE` 设为分配给本次评测的卡数，单卡时设为 1。

```bash
NPROC_PER_NODE=2 bash scripts/distributed_zmq_server.sh \
  --config "$cfg" --ckpt-path "$panthera_ckpt" \
  --frontend-bind tcp://127.0.0.1:15555 --backend-bind tcp://127.0.0.1:15556 \
  --cfg-options inference_model.moe_backend=triton_ordered
```

`fluxvla_panthera` 评测客户端按所选协议确定默认端口，`host` 和 `port` 可在评测配置覆盖。两条路径都核对服务返回的 checkpoint，并传递每次预测的随机种子和可选的固定噪声。

## 推理实现的边界

| 阶段 | 原生实现                                                                                                                                                                                                        |
| ---- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 权重 | 基础版和 RoboTwin 版各有 6 个分片，共 1,708 个张量。每版装载 1,632 个推理参数及持久缓冲区，按完整键名跳过 76 个训练用投影头张量。深度、视频查询和共享查询投影仍参与推理。加载器检查缺键、多键、错误归属和形状。 |
| 输入 | 顶视、左腕、右腕图像先缩放到 256 × 256，再交给 Qwen processor。指令按官方模板编码。状态按官方实际执行的 `q01/q99` 公式归一化，打包为 55 维。机器人统计量与上游一致。                                            |
| 前缀 | Qwen3-VL 生成图像特征、三组 DeepStack 特征、文本与可学习查询。沿用 Transformers 4.57 的多模态位置规则，在本次预测内复用 36 层前缀 KV。                                                                          |
| 动作 | 宽度 768 的动作专家使用时间条件归一化，每层从 32 个专家中选 4 个，并加上共享专家。融合路径迁入官方分组 MoE Triton 实现。10 次更新得到 `[B,50,55]`。                                                             |
| 输出 | 输出变换仅执行一次反归一化，从 0 起算的槽位 0–11 取双臂、28–29 取左右夹爪，返回 `[50,14]`。第 7、14 个通道分别控制左右夹爪。                                                                                    |

官方 FP32 入口在加载阶段会把语言解码器、动作注意力和动作末层归一化这 651 个张量先舍入到 BF16，再升为 FP32。原生加载器复现这个顺序。采样期间使用与官方一致的 PyTorch FP32 矩阵乘法精度设置，返回后恢复原设置。评测采用单进程串行调用，每次预测重新构建前缀缓存。[模型注册](../fluxvla/models/vlas/lingbot_vla_v2.py) · [前缀与采样](../fluxvla/models/third_party_models/lingbot_vla_v2/model.py) · [机器人映射](../fluxvla/transforms/lingbot_robotwin.py) · [上游源码及统计量](https://github.com/Robbyant/lingbot-vla-v2/tree/be969b8fd117fb70550c5d4bf4bc328211b5b1b6)

## 验收记录

FluxVLA 基线为 `b1f2dda`，LingBot 为 `be969b8`，RoboTwin 为 `13c3c47ff4312dd62484bcd51be034af55c062d1`。两端均用 A100-SXM4-80GB、PyTorch 2.8.0+cu128，原生使用 Transformers 5.3.0、Triton 3.4.0 和 flash-attn 2.8.3.post1，官方对照使用 Transformers 4.57.3。基础版使用同一 6B 网络和 RoboTwin 输入配置，验证了全部分片可装载且动作形状为 `[50,14]`、全部为有限值。下列动作对照和仿真成绩均来自 RoboTwin 微调版。

用三个不同场景的真实仿真观测回放，包含不同的指令、关节姿态和夹爪开合。每次将官方保存的相同初始噪声传给原生模型，按 50 步的全部元素取最大绝对误差。

| 观测              | 首次去噪速度 | 归一化动作 | 14 维关节目标 |
| ----------------- | -----------: | ---------: | ------------: |
| lift_pot          |     0.002819 |   0.001116 |      0.000422 |
| handover_block    |     0.013312 |   0.002224 |      0.000820 |
| pick_dual_bottles |     0.004530 |   0.000450 |      0.000189 |
| 预先固定的容差    |        0.015 |      0.015 |         0.006 |

表中误差向上取到小数点后六位。三条观测的预处理张量、位置编码、前缀嵌入、三组 DeepStack 特征、36 层 K/V 都逐元素一致。上表的主对照使用官方 eager FP32，另与官方开启 `torch.compile` 的结果比较，最终物理动作的最大绝对误差为 0.000684。MoE 的并行累加会使重复运行略有变化。录制参考张量时直接初始化上游的同一 `FeatureTransform`，使用官方 YAML 和默认统计量；成对闭环及耗时对照使用原版 `Server.reset('robotwin')`。官方采样会原地更新噪声，固定噪声回放分别传入副本。

| 成对闭环 · clean / unseen | 官方 eager | FluxVLA 原生 |
| ------------------------- | ---------: | -----------: |
| lift_pot                  |        1/1 |          1/1 |
| handover_block            |        1/1 |          1/1 |
| pick_dual_bottles         |        1/1 |          1/1 |

两端使用同一批仿真资产、场景种子 100000 和 50 步重规划。成对验证在测试用 RoboTwin 检出目录暂时固定了指令生成器的 Python 随机种子，日志确认各任务的两条指令完全相同。官方策略独立进程采样噪声。闭环每项仅一次，适用于检查链路，估算任务成功率需要更多回合。关闭官方服务并恢复原版指令生成器后，另从 FluxVLA 标准入口独立跑通了 `lift_pot`，结果为 1/1。

| 单卡 FP32，每次预测 50 步 | 首次模型 / 端到端 | 模型 P50 / P95 | 端到端 P50 / P95 | 峰值已分配显存 |
| ------------------------- | ----------------: | -------------: | ---------------: | -------------: |
| FluxVLA 原生              |  1,145 / 1,180 ms |   497 / 502 ms |     510 / 513 ms |      23.59 GiB |
| 官方 eager                |  3,633 / 3,673 ms |   666 / 815 ms |     681 / 831 ms |      24.12 GiB |

在同一张 A100 上分别使用相同相机观测、batch 1、同步计时。首次调用从权重装载完成后开始，磁盘编译缓存已存在。排除前两次调用后统计 20 次，峰值为 PyTorch CUDA allocator 的已分配显存。官方默认启用编译，本表的官方一行仅衡量 eager。端到端含预处理与动作回传，不含仿真执行及网络传输。

## 重放与证据

验收使用的回放目录保存了原始观测、对照张量、预设容差、版本信息和闭环日志。`final-parity.json` 含每个关节通道、每一层 KV 的误差、样本 SHA-256、六个分片计数和各次延迟。`final-base.json` 是基础版报告，`official-repeat.json` 记录官方重复推理的逐通道差异。`reference-benchmark.json` 为官方耗时，`paired-results/` 和 `paired-official.log` 为成对闭环结果。复现回放需要准备这些验收文件。RoboTwin 内联统计量的 SHA-256 以排序键、无额外空白的 JSON 字节计算。

```bash
fixtures=/path/to/lingbot-native-validation
PYTHONPATH="$PWD" python tools/validate_lingbot_vla_v2.py \
  --checkpoint "$ckpt" --fixtures "$fixtures" --benchmark-runs 20 \
  --output /tmp/lingbot-robotwin-parity.json
```

基础版可将 `--checkpoint` 换成 `Robbyant--lingbot-vla-v2-6b/snapshots/master` 目录，并加上 `--base-smoke`。离线回放使用 `obsN.npz` 的三路 HWC 图像、`qpos`、`instruction`，以及 `refN.safetensors` 的输入、前缀、噪声、首步速度、归一化动作和物理动作。回放工具同时读取目录中的 `prefix_cacheN.safetensors` 和 `compiledN.safetensors`（如已录制）。[回放工具](../tools/validate_lingbot_vla_v2.py) · [配置](../configs/lingbot_vla_v2/lingbot_vla_v2_robotwin_panthera_inference.py)
