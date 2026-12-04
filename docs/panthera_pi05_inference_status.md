# Panthera PI0.5 推理优化与部署实测

启动策略服务、运行 300 步模拟闭环和连接实机的命令见[部署与 rollout 指南](./panthera_pi05_rollout_guide.md)。文中的本地产物路径均以仓库根目录为起点。

## 1. 从 Eager 到 Round 3

**FP8 Full 的 10 步模拟闭环异步 P95 从 Round 2 的 68.68 ms 降到 56.60 ms。** 两轮各有 32/32 个续接块使用同一前缀，Round 2 为 `prefix_len=5`，Round 3 为 `prefix_len=4`。当前 P95 距 30 Hz 下两个控制周期的 66.67 ms 门槛还有 **10.07 ms**。Round 2 闭环 `work_dirs/panthera_15000_round2_dry_run_summary.json` · Round 3 闭环 `work_dirs/panthera_15000_round3_dry_run_summary.json`

**通用高精度部署推荐 `mxfp8`。** 10 步图重放 **40.43 ms**，prefix 直调 **41.95 ms（23.84 Hz）**，SHM IPC P95 **42.78 ms**，闭环异步 P95 **48.16 ms**，稳态 / 峰值显存 **3.92 / 4.34 GiB**。在主基准上，`native_seed` 的关节 Δ 余弦在 `prefix` 和 `none` 下分别为 **0.996276** 和 **0.997616**，均高于 Round 2 FP8 Full 对应的 0.996160 和 0.995528。在 RTX 5090 同权重 30 场景 RoboTwin 闭环评测中，`mxfp8` 取得 **21/30（70.0%）** 任务成功（OpenPI 基线 22/30，McNemar `p = 1.0000`）与 **13/30（43.3%）** 物理通过（与基线完全持平），闭环端到端 TCP RTT P50 从 299.37 ms 降至 **26.87 ms（11.14×）**。

**速度和显存优先时选择 `nvfp4`。** 10 步图重放 **33.42 ms**，prefix 直调 **34.91 ms（28.64 Hz）**，SHM IPC P95 **35.78 ms**，闭环异步 P95 **40.86 ms**，稳态 / 峰值显存 **3.16 / 3.59 GiB**。6 步图重放 **27.06 ms**，直调 **28.31 ms（35.32 Hz）**，SHM IPC P95 **29.22 ms**，折算前缀为 3 步。该配置在模拟闭环中的异步 P95 为 **33.94 ms**，32/32 个续接块实际使用 4 步前缀。

Gate 3 在 RTX 5060 Ti（Blackwell `sm_120`）、PyTorch `2.8.0+cu128`、CUDA 12.8 上使用同一份 Panthera 15k 权重。主基准固定 `seed=7`、双路 640 × 480 RGB、50 个有效 token 和 10 步去噪，每种直调模式及传输预热 5 次、计时 30 次。CUDA Graph 重放取设备事件均值，直调对 `predict_action` 同步计时，Hz 取均值的倒数。下表的直调和传输均使用 5 步 RTC 输入前缀，闭环前缀由延迟预算决定。Round 3 基准 `work_dirs/panthera_15000_pi05_round3_bench.md` · 逐样本 JSON `work_dirs/panthera_15000_pi05_round3_bench.json`

| 轮次 · 后端 | 图重放均值（ms） | prefix 直调均值（ms）/ Hz | 传输及 RTT 均值 / P95（ms） | 稳态 / 峰值（GiB） | 关节 Δ 余弦（none / prefix） | 闭环异步 P95（ms）/ 稳态前缀（步） |
| --- | --- | --- | --- | --- | --- | --- |
| Round 1 · Eager | — | 193.77 / 5.16 | TCP 198.34 / 207.81 | 6.98 / 7.07 | 基准 | — |
| Round 1 · Triton Legacy | — | 96.67 / 10.34 | IPC 99.81 / 100.91 | 6.44 / 6.87 | 0.999771 / 0.999737 | 114.89 / 6 |
| Round 2 · Eager | — | 195.84 / 5.11 | TCP 197.62 / 199.36 | 6.98 / 7.07 | 基准 | — |
| Round 2 · Triton Legacy | 93.88 | 97.08 / 10.30 | IPC 98.66 / 99.09 | 6.44 / 6.87 | 0.999771 / 0.999737 | — |
| Round 2 · BF16 cuBLAS | 88.44 | 89.00 / 11.24 | IPC 93.40 / 96.02 | 6.27 / 6.69 | 0.999806 / 0.999790 | 103.28 / 6 |
| Round 2 · FP8 Prefill | 59.55 | 63.51 / 15.75 | IPC 64.59 / 66.49 | 4.18 / 4.60 | 0.995558 / 0.996056 | — |
| Round 2 · FP8 Full | 52.07 | 55.72 / 17.95 | IPC 57.58 / 59.25 | 3.90 / 4.32 | 0.995528 / 0.996160 | 68.68 / 5 |
| Round 3 · Eager | — | 181.38 / 5.51 | SHM IPC 182.49 / 183.00 | 6.98 / 7.07 | 1.000000 / 1.000000 | — |
| Round 3 · Triton Legacy | 87.35 | 88.89 / 11.25 | SHM IPC 89.50 / 89.84 | 6.44 / 6.87 | 0.999771 / 0.999737 | — |
| Round 3 · BF16 cuBLAS | 81.14 | 82.65 / 12.10 | SHM IPC 83.27 / 83.64 | 6.27 / 6.69 | 0.999806 / 0.999790 | 87.86 / 5 |
| Round 3 · FP8 Prefill | 55.71 | 57.22 / 17.48 | SHM IPC 57.71 / 58.02 | 4.14 / 4.56 | 0.995558 / 0.996056 | — |
| Round 3 · FP8 Full | 49.03 | 50.53 / 19.79 | SHM IPC 51.33 / 51.62 | 3.85 / 4.27 | 0.995528 / 0.996160 | 56.60 / 4 |
| Round 3 · MXFP8 | 40.43 | 41.95 / 23.84 | SHM IPC 42.52 / 42.78 | 3.92 / 4.34 | 0.997616 / 0.996276 | 48.16 / 4 |
| Round 3 · NVFP4 | 33.42 | 34.91 / 28.64 | SHM IPC 35.46 / 35.78 | 3.16 / 3.59 | 0.993782 / 0.990590 | 40.86 / 4 |

关节 Δ 余弦取 `native_seed`，以同轮 Eager 10 步为参考，从六个关节位置减去观测关节角后比较整个动作块。Round 3 的传输列统一取 SHM IPC，历史行标出当时的 TCP 或 IPC。“—”表示该轮无对应测量。Round 1 基准 `work_dirs/panthera_15000_pi05_bench.md` · Round 1 闭环 `work_dirs/panthera_15000_dry_run_summary.json` · Round 2 基准 `work_dirs/panthera_15000_pi05_round2_bench.md` · Round 2 闭环 `work_dirs/panthera_15000_round2_dry_run_summary.json`

**NVFP4 的 FFN 旋转块大小和符号在 `seed=7` 上校准。** 同一 50-token 主输入、10 步下，`native_seed` / `shared_noise` 与 `none` / `prefix` 交叉组成的四组关节 Δ 余弦为 **0.990590–0.995407**。换成 44-token 输入，`native_seed + prefix` 为 **0.934264**（MXFP8 为 **0.991295**）。独立 `seed=19` 四组的最低值为 **0.558927**（MXFP8 为 **0.971941**）。这些数值衡量离线动作一致性，实机任务成功率仍待实测。Round 3 动作与瀑布 `work_dirs/panthera_15000_pi05_round3_bench.md` · 校准与独立种子对照 `work_dirs/round3_logs/stage3_ablation.json`

### 三轮推理架构

- **Round 1** 将双相机的 512 个 SigLIP 图像 token 与最多 64 个提示 token 拼成最长 576 的编码序列。RTC 模型在 CPU 上打包权重，把保留的词嵌入和推理缓冲移到 GPU，释放已打包的 Eager 模块。固定形状的 Triton 前向用一张 CUDA Graph 重放，10 步 prefix 直调从 193.77 ms 降到 96.67 ms。本地记录 `work_dirs/handoff_progress.md`。
- **Round 2** 将 Gemma 的 gate/up 合并为一次 cuBLAS GEMM。编码器用 Flash-GQA，动作解码器用 Split-KV。FP8 Prefill 量化视觉和语言编码，FP8 Full 进一步量化动作解码。附录 B 给出算子耗时、尺度布局、主机预处理与 IPC 的实现细节。
- **Round 3** 按提示长度和缓存复用模式选择 CUDA Graph，在 Blackwell 上增加 MXFP8 和 NVFP4。共享内存减少线上请求的字节数，事件轮询缩短回复就绪后的等待时间。下文按同一输入列出每项增益。[RTC 模型](../fluxvla/models/vlas/pi05_flowmatching_inference_rtc.py) · [推理算子](../fluxvla/ops/triton/pi05_fast_ops.py)

## 2. Round 3 七项优化与实测

### Item 1 · 事件驱动的策略回复

runner 提交请求后立即进入下一轮 `PolicyClient.poll(timeout_s)`。ZMQ 回复就绪即唤醒，等待上限受请求超时和轨迹预留截止时间约束。独立成对实验固定 FP8 Full、10 步、桶 64、GPU PIL 和 SHM IPC，每组 300 条命令、接受 33 个块、丢弃 0 个。从服务端打包回复到客户端返回的平均唤醒时间由 **4.59 ms 降至 0.20 ms**，异步闭环 P95 由 **67.12 ms 降至 56.98 ms**。成对轮询实验 `work_dirs/panthera_15000_pi05_round3_bench.md`

### Item 2 · 按提示长度选择 CUDA Graph

模型按有效 token 数选择能容纳输入的最小桶。`(32, 48, 64)` 的图共用一份权重与预分配缓冲。37 和 44 个 token 均落在桶 48。对相同输入改用桶 64，BF16 cuBLAS、FP8 Full、MXFP8 和 NVFP4 在两种噪声下的动作最大绝对差均为 **0.0**。FP8 Full 在两条输入上分别节省图重放 **0.134 ms** 和 **0.173 ms**。主基准的 50-token 提示自动选桶 64。分桶与动作对照 `work_dirs/panthera_15000_pi05_round3_bench.md`

### Item 3A / 3B · 逐位一致的图像预处理与共享内存 IPC

**3A · GPU PIL。** GPU 按水平、垂直两遍执行可分离双线性缩放，复现 Pillow `libImaging` 的 22 位定点系数和舍入。末遍合并填充与归一化查表（LUT），直接输出 `_images_nhwc_bf16`。双相机缩放加归一化均值由 **2.254 ms 降到 0.285 ms**，完整 `PrivateInferenceDataset` 由 **2.094 ms 降到 0.372 ms**，计入页锁定主机拷贝与上传。还原像素对 CPU PIL 的最大 uint8 差为 **0**，按对应布局和精度比较的最大浮点差为 **0 ULP**。图像计时与逐像素对照 `work_dirs/panthera_15000_pi05_round3_bench.md`

**3B · 两槽 POSIX `SharedMemory`。** 客户端把大数组写入交替使用的槽，ZMQ 只传共享内存名、偏移、形状和类型等描述符，服务端零拷贝读取数组视图。50-token 主基准的 MessagePack 请求体从 **1,845,036 B 降至 1,912 B（−99.90%）**，仅计线上请求字节。44-token 瀑布中的字节数单列在下表。TCP、RAW_IPC、SHM_IPC 对照 `work_dirs/panthera_15000_pi05_round3_bench.md`

### Item 4 · 去噪步数的速度与动作一致性

同一 50-token 输入上扫描 10、8、6、5、4 步。每格依次为 **prefix 直调均值（ms）/ 对 Eager 10 的关节 Δ 余弦**，动作比较使用 `native_seed`。原始报告同时列出 `none`、P50、P95 和同后端 10 步参考。四后端 Pareto 扫描 `work_dirs/panthera_15000_pi05_round3_bench.md`

| 去噪步数 | BF16 cuBLAS | FP8 Full | MXFP8 | NVFP4 |
| --- | --- | --- | --- | --- |
| 10 | 82.65 / 0.999790 | 50.53 / 0.996160 | 41.95 / 0.996276 | 34.91 / 0.990590 |
| 8 | 78.30 / 0.998724 | 47.70 / 0.997493 | 38.79 / 0.993577 | 31.61 / 0.990337 |
| 6 | 73.68 / 0.992474 | 44.53 / 0.997908 | 35.55 / 0.987741 | 28.31 / 0.989008 |
| 5 | 71.38 / 0.986495 | 42.92 / 0.994816 | 33.95 / 0.979025 | 26.69 / 0.983853 |
| 4 | 69.12 / 0.969990 | 41.34 / 0.986020 | 32.43 / 0.961735 | 25.04 / 0.977267 |

三种低精度后端另测 **SHM_IPC 往返均值 / P95（ms）/ 折算前缀（步）**。按 `ceil(P95秒 × 30) + 2` 估算，NVFP4 的 8 步和 6 步均落在 3 步档。SHM_IPC 步数扫描 `work_dirs/panthera_15000_pi05_round3_bench.md`

| 去噪步数 | FP8 Full | MXFP8 | NVFP4 |
| --- | --- | --- | --- |
| 10 | 51.327 / 51.617 / 4 | 42.521 / 42.779 / 4 | 35.464 / 35.781 / 4 |
| 8 | 48.111 / 48.375 / 4 | 39.388 / 39.911 / 4 | 32.136 / 32.534 / 3 |
| 6 | 44.969 / 45.216 / 4 | 36.101 / 36.396 / 4 | 28.960 / 29.216 / 3 |

### Item 5 · 视觉语言与动作解码的多速率推理

`full` 更新 SigLIP 视觉特征和语言前缀 K/V。`reuse_vision` 复用视觉特征，重新计算语言前缀。`reuse_prefill` 复用前缀 K/V，只运行动作解码器（`decode_only`）。`trajectory.prefill_interval=2` 让异步控制端交替请求完整预填充和仅解码。首块及超时或拒收后的恢复块重新填充缓存。[模型实现](../fluxvla/models/vlas/pi05_flowmatching_inference_rtc.py) · [控制循环](../deploy/panthera/runner.py)

每格为 50-token 输入的**直调均值（ms）/ Hz**。MXFP8 仅解码在 10 步和 6 步分别达到 **59.2 Hz** 和 **97.5 Hz**。`interval_2` 按一个完整块和一个仅解码块取平均。Gate 4 另列两类请求在控制循环中的实测分布。多速率基准 `work_dirs/panthera_15000_pi05_round3_bench.md`

| 后端 | 去噪步数 | `full` | `reuse_vision` | `decode_only` | `interval_2` |
| --- | --- | --- | --- | --- | --- |
| MXFP8 | 10 | 41.952 / 23.837 | 37.410 / 26.731 | 16.881 / 59.237 | 29.417 / 33.994 |
| MXFP8 | 6 | 35.554 / 28.127 | 30.707 / 32.566 | 10.261 / 97.457 | 22.907 / 43.654 |
| NVFP4 | 10 | 34.910 / 28.645 | 30.218 / 33.093 | 16.932 / 59.060 | 25.921 / 38.578 |
| NVFP4 | 6 | 28.313 / 35.320 | 23.550 / 42.463 | 10.285 / 97.226 | 19.299 / 51.816 |

### Item 6 / Item 7 · Blackwell 原生块缩放 GEMM

**Item 6 · MXFP8（Option A）。** 在 `sm_120` 上使用全速（unthrottled）块缩放 Tensor Core 路径。M1 在 SigLIP 线性层使用 `e4m3` 数据，每 32 个值共享一个 `e8m0` 尺度。M3 对 Gemma-2B 编码器先做通道均衡再量化为 MXFP8。Gemma 动作解码器沿用 outer FP8，即逐 token 激活尺度与逐输出通道权重尺度。[块权重布局](../fluxvla/ops/triton/pi05_block_weights.py) · Option A 对照 `work_dirs/round3_logs/stage3_ablation.json`

**Item 7 · NVFP4。** `enc_ffn` 仅把 Gemma-2B 编码器 FFN 的 gate/up 和 down 投影改用 Hadamard 旋转后的 4 位乘法。`e2m1x2` 每字节打包两个数，每 16 个值共享一个 `e4m3` 尺度。ViT 与编码器注意力保留 MXFP8，动作解码器保留 outer FP8。下表在 `seed=7` 上对五种 4 位范围分别取图重放 P50 和四组动作对照的最低余弦。NVFP4 范围对照 `work_dirs/panthera_15000_pi05_round3_bench.md`

| 范围 | 4 位投影 | 图重放 P50（ms） | 最低关节 Δ 余弦 |
| --- | --- | --- | --- |
| (a) `enc_ffn` | Gemma-2B 编码器第 0–16 层 FFN | 33.439 | 0.990590 |
| (b) `enc_all_vit_ffn` | Gemma 编码器的注意力和 FFN，以及 SigLIP 的 FFN | 32.527 | 0.406858 |
| (c) `prefill` | SigLIP 与 Gemma 编码器的注意力和 FFN 投影 | 32.372 | 0.265882 |
| (c+) `prefill_decoder_gate` | 预填充及解码器 gate/up | 31.212 | 0.264747 |
| (d) `full` | 预填充及解码器 Transformer 线性层 | 30.720 | 0.274522 |

Stage 3 审计覆盖 **109** 个已测 Triton 特化，`ptxas` 报告 **0** 次寄存器溢出。Nsight 在 MXFP8 和 NVFP4 的 `full`、`reuse_vision`、`reuse_prefill` 三种 `_run_forward` 路径内均记录 **0** 次主机同步。编译与 Nsight 记录 `work_dirs/round3_logs/stage3_ablation.json`

### 七项优化的增量瀑布（Incremental 7-Item Optimization Waterfall）

固定 **44 个有效 token、原生采样（`seed=7`）、5 步 RTC 输入前缀**，每行均用相同图像、状态和动作前缀。基线在本轮重测 Round 2 的 FP8 Full 配置（CPU PIL、raw IPC、`poll(0)` 后休眠 5 ms、固定桶 64、10 步）。前置项给出每行的比较对象。第 4 项和第 5 项分别从对应精度与步数分支，传输对照沿用同一组直调计时。原始瀑布 `work_dirs/panthera_15000_pi05_round3_bench.md`

| 配置 | 前置项 | 图均值（ms） | 直调均值（ms）/ Hz | 预处理 / 唤醒均值（ms） | IPC 均值 / P95（ms） | 请求体均值（B） | 稳态 / 峰值（GiB） | 关节 Δ 余弦 | 对基线动作最大差 | IPC P95 节省（ms，较前置项 / 基线） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 基线 · FP8 Full | — | 49.136 | 52.479 / 19.06 | 2.314 / 2.562 | 56.402 / 56.901 | 1845000.0 | 3.867 / 4.273 | 0.995627 | 0.00000000 | +0.000 / +0.000 |
| 3A · GPU PIL | 基线 | 49.394 | 50.812 / 19.68 | 0.540 / 4.192 | 56.312 / 56.658 | 1845000.0 | 3.867 / 4.273 | 0.995627 | 0.00000000 | +0.243 / +0.243 |
| 3B · SHM IPC | 3A | 49.394 | 50.812 / 19.68 | 0.540 / 4.847 | 55.956 / 56.038 | 1876.0 | 3.867 / 4.273 | 0.995627 | 0.00000000 | +0.621 / +0.863 |
| 1 · 事件轮询 | 3B | 49.394 | 50.812 / 19.68 | 0.540 / 0.134 | 51.233 / 51.579 | 1876.0 | 3.867 / 4.273 | 0.995627 | 0.00000000 | +4.459 / +5.322 |
| 2 · 自适应桶 | 1 | 49.220 | 50.726 / 19.71 | 0.574 / 0.138 | 51.160 / 51.447 | 1876.0 | 3.867 / 4.273 | 0.995627 | 0.00000000 | +0.132 / +5.454 |
| 6 · MXFP8 | 2 | 40.463 | 41.932 / 23.85 | 0.540 / 0.250 | 42.751 / 43.121 | 1876.0 | 3.933 / 4.339 | 0.991295 | 0.01171637 | +8.326 / +13.779 |
| 7 · NVFP4 | 6 | 33.408 | 34.860 / 28.69 | 0.517 / 0.141 | 35.432 / 35.769 | 1876.0 | 3.180 / 3.586 | 0.934264 | 0.14059687 | +7.352 / +21.132 |
| 4 · MXFP8 8 步 | 6 | 37.291 | 38.647 / 25.88 | 0.559 / 0.154 | 39.219 / 39.652 | 1876.0 | 3.951 / 4.368 | 0.994547 | 0.01729786 | +3.469 / +17.248 |
| 4 · MXFP8 6 步 | MXFP8 8 步 | 34.075 | 35.330 / 28.30 | 0.540 / 0.152 | 36.017 / 36.487 | 1876.0 | 3.961 / 4.361 | 0.990540 | 0.02440923 | +3.165 / +20.414 |
| 5 · MXFP8 10 步 `interval_2` | 6 | 28.269 | 29.413 / 34.00 | 0.271 / 0.180 | 30.014 / 42.550 | 1883.5 | 3.957 / 3.959 | 0.991295 | 0.01171637 | +0.571 / +14.351 |
| 5 · MXFP8 10 步 `decode_only` | 6 | 16.076 | 16.894 / 59.19 | 0.003 / 0.137 | 17.465 / 17.990 | 1891.0 | 3.957 / 3.959 | 0.991295 | 0.01171637 | +25.132 / +38.911 |
| 5 · MXFP8 6 步 `interval_2` | MXFP8 6 步 | 21.863 | 22.806 / 43.85 | 0.272 / 0.160 | 23.397 / 36.091 | 1883.5 | 3.969 / 4.361 | 0.990540 | 0.02440923 | +0.396 / +20.810 |
| 5 · MXFP8 6 步 `decode_only` | MXFP8 6 步 | 9.650 | 10.282 / 97.25 | 0.003 / 0.143 | 10.701 / 10.953 | 1891.0 | 3.969 / 4.361 | 0.990540 | 0.02440923 | +25.534 / +45.947 |
| 4 · NVFP4 8 步 | 7 | 30.225 | 31.520 / 31.73 | 0.514 / 0.146 | 32.048 / 32.304 | 1876.0 | 3.198 / 3.615 | 0.940998 | 0.13473868 | +3.465 / +24.597 |
| 4 · NVFP4 6 步 | NVFP4 8 步 | 27.008 | 28.213 / 35.44 | 0.487 / 0.124 | 28.663 / 29.010 | 1876.0 | 3.208 / 3.608 | 0.949430 | 0.12106955 | +3.294 / +27.891 |
| 5 · NVFP4 10 步 `interval_2` | 7 | 24.752 | 25.903 / 38.60 | 0.260 / 0.189 | 26.435 / 35.622 | 1883.5 | 3.204 / 3.206 | 0.934264 | 0.14059687 | +0.147 / +21.279 |
| 5 · NVFP4 10 步 `decode_only` | 7 | 16.097 | 16.947 / 59.01 | 0.003 / 0.129 | 17.415 / 17.852 | 1891.0 | 3.204 / 3.206 | 0.934264 | 0.14059687 | +17.917 / +39.049 |
| 5 · NVFP4 6 步 `interval_2` | NVFP4 6 步 | 18.330 | 19.248 / 51.95 | 0.245 / 0.220 | 19.827 / 28.908 | 1883.5 | 3.216 / 3.608 | 0.949430 | 0.12106955 | +0.102 / +27.993 |
| 5 · NVFP4 6 步 `decode_only` | NVFP4 6 步 | 9.652 | 10.283 / 97.24 | 0.003 / 0.204 | 10.872 / 11.079 | 1891.0 | 3.216 / 3.608 | 0.949430 | 0.12106955 | +17.930 / +45.821 |

关节 Δ 余弦以同一输入的 Eager 10 步为参考。每行经 IPC 返回的动作对本行直调动作的最大绝对差均为 **0.00000000**。`interval_2` 的 IPC 逐请求交替实测，图和直调列取两种模式的均值。主基准的 50-token 请求体较长，因此字节数也不同。逐项及累计收益 `work_dirs/panthera_15000_pi05_round3_bench.md`

## 3. Gate 4 · 十次 300 步模拟闭环

10 次运行各由独立策略进程、双路模拟相机和模拟机械臂完成 300 个控制步，共 **3,000 条命令，323/323 个预测块接受，0 个丢弃**。接受数包含每次 `prefix_len=0` 的首块。稳态前缀及延迟只统计后续异步块，计时从取帧前到 `robot.submit()` 返回，单位为 ms。Gate 4 汇总、预设哈希与参数 `work_dirs/panthera_15000_round3_dry_run_summary.json`

| 后端 | 去噪步数 | `prefill_interval` | 命令 | 接受 / 总块数 | 丢弃 | 稳态 `prefix_len`（命中 / 续接） | 异步均值 | P50 | P95 | 标准差 | 原始日志 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BF16 cuBLAS | 10 | 1 | 300 | 26/26 | 0 | 5（25/25） | 87.44 | 87.35 | 87.86 | 0.27 | `deploy/runs/1796283852090075988_dry-run/rollout.jsonl` |
| FP8 Full | 10 | 1 | 300 | 33/33 | 0 | 4（32/32） | 56.10 | 56.01 | 56.60 | 0.24 | `deploy/runs/1796284231760165435_dry-run/rollout.jsonl` |
| MXFP8 | 10 | 1 | 300 | 33/33 | 0 | 4（32/32） | 47.56 | 47.47 | 48.16 | 0.34 | `deploy/runs/1796283914481350931_dry-run/rollout.jsonl` |
| MXFP8 | 8 | 1 | 300 | 33/33 | 0 | 4（32/32） | 44.46 | 44.26 | 44.97 | 1.05 | `deploy/runs/1796283947237528941_dry-run/rollout.jsonl` |
| MXFP8 | 6 | 1 | 300 | 33/33 | 0 | 4（32/32） | 41.72 | 40.97 | 46.56 | 1.84 | `deploy/runs/1796283978906339874_dry-run/rollout.jsonl` |
| NVFP4 | 10 | 1 | 300 | 33/33 | 0 | 4（32/32） | 40.36 | 40.32 | 40.86 | 0.24 | `deploy/runs/1796284023492829881_dry-run/rollout.jsonl` |
| NVFP4 | 8 | 1 | 300 | 33/33 | 0 | 4（32/32） | 37.36 | 36.95 | 39.86 | 1.44 | `deploy/runs/1796284069122281006_dry-run/rollout.jsonl` |
| NVFP4 | 6 | 1 | 300 | 33/33 | 0 | 4（32/32） | 33.65 | 33.71 | 33.94 | 0.19 | `deploy/runs/1796284113998066064_dry-run/rollout.jsonl` |
| MXFP8 | 10 | 2 | 300 | 33/33 | 0 | 4（32/32） | 35.07 | 37.68 | 47.66 | 12.48 | `deploy/runs/1796284146455823918_dry-run/rollout.jsonl` |
| NVFP4 | 10 | 2 | 300 | 33/33 | 0 | 4（32/32） | 31.49 | 31.61 | 41.84 | 9.19 | `deploy/runs/1796284190818681245_dry-run/rollout.jsonl` |

BF16 cuBLAS 的无样本先验为 6 步，25/25 个异步块实测为 5 步。FP8 Full、MXFP8 和 NVFP4 的先验为 0.060 s，使用这三种预设的其余九次运行中，所有续接块均取 4 步。`DelayBudget` 有样本后取最近最多 20 次延迟的 P95。[延迟预算](../deploy/panthera/trajectory.py)

**`prefill_interval=2` 的 10 步闭环分项。** 两种后端分别记录了 16 个完整预填充续接块和 16 个仅解码续接块。混合 P50 和标准差同时受两种耗时分布影响。下表分别取 JSON 的 `end_to_end_async_by_mode_ms`。异步分组统计 `work_dirs/panthera_15000_round3_dry_run_summary.json`

| 后端 | 续接模式 | 块数 | 均值（ms） | P50（ms） | P95（ms） | 标准差（ms） |
| --- | --- | --- | --- | --- | --- | --- |
| MXFP8 | `full_prefill` | 16 | 47.50 | 47.37 | 48.20 | 0.59 |
| MXFP8 | `decode_only` | 16 | 22.65 | 22.28 | 24.20 | 1.50 |
| NVFP4 | `full_prefill` | 16 | 40.63 | 40.24 | 43.68 | 1.21 |
| NVFP4 | `decode_only` | 16 | 22.35 | 22.22 | 23.36 | 0.45 |

## 4. 部署预设与延迟先验

两份 async 预设共用 `checkpoints/openpi_panthera_15000/model.safetensors`，默认均为 10 步去噪、50 × 7 动作块、30 Hz 控制、prefix RTC、`execute_steps=15`、2 步余量和 `prefill_interval=1`。启动器默认加载 Eager。表中“初始前缀”仅用于 warmup 前的先验折算，warmup 后自动按实测 P95 更新（Gate 4 历史评测时 BF16 / 低精度曾分别设置 `execute_steps=10 / 8`，详见汇总 JSON）。

| 部署预设 | 模型配置 | 默认后端（可覆盖） | 默认传输 | `execute_steps` | 先验（s）/ 初始前缀（步） |
| --- | --- | --- | --- | --- | --- |
| [openpi_panthera_15000_async.yaml](../deploy/configs/openpi_panthera_15000_async.yaml) | [pi05_paligemma_panthera_inference.py](../configs/pi05/pi05_paligemma_panthera_inference.py) | Eager | TCP | 15 | 0.25 / 10 |
| [openpi_panthera_15000_async_kernel.yaml](../deploy/configs/openpi_panthera_15000_async_kernel.yaml) | [pi05_paligemma_panthera_rtc_kernel_inference.py](../configs/pi05/pi05_paligemma_panthera_rtc_kernel_inference.py) | `mxfp8`（支持 `cublas` / `triton_legacy` / `fp8` / `fp8_prefill` / `nvfp4`） | SHM IPC | 15 | 0.060 / 4 |

Eager 使用 `PI05FlowMatching` 和 `tcp://127.0.0.1:5555`。加速预设使用 `PI05FlowMatchingRTCInference` 和本机 `ipc:///tmp/panthera_pi05.sock`，未压缩的大数组通过共享内存传输。切换其他加速后端时，在 `openpi_panthera_15000_async_kernel.yaml` 上通过 `--set policy.kernel_backend=<backend>` 覆盖即可（例如 `cublas`、`triton_legacy`、`fp8`、`fp8_prefill`、`nvfp4`）。[配置加载](../deploy/panthera/config.py) · [服务参数映射](../deploy/panthera/serve.py)

`execute_steps` 是策略重新规划的名义间隔（默认 15 步，按需可用 `--set trajectory.execute_steps=8` 提高刷新频率至 3.75 Hz）。`policy.denoise_steps` 控制一次推理的迭代次数，`trajectory.prefill_interval` 控制几次请求刷新一次视觉语言前缀。

## 5. Round 3 验收汇总（Gate 1–4）

下表引用 Round 3 当时的验收记录。Gate 2 使用 GPU，Gate 4 的相机和机械臂均为模拟设备。

| 验收项 | 实测结果 | 本地记录 |
| --- | --- | --- |
| Gate 1 · 部署 CPU 回归 | Round 3 为 127 项通过；配置收口后（`d5a0051`）为 124 项通过、5 个子测试通过，`panthera.sh check` 覆盖全部 6 种后端，控制端通过零 Torch 导入检查。 | `work_dirs/round3_logs/stage5_result.md` |
| Gate 2 · 部署、内核与 checkpoint 联合回归 | 253 项通过，另有 5 个子测试通过。LingBot 15k 因缺少本地 checkpoint 跳过 1 项。 | `work_dirs/round3_logs/stage5_result.md` |
| Gate 3 · 七后端基准 | 相同 15k 权重和输入，分别测图重放、prefix 直调、三种传输和动作一致性。44-token 增量瀑布共 19 行。 | `work_dirs/panthera_15000_pi05_round3_bench.json` |
| Gate 4 · 模拟闭环 | 10 次各 300 步，接受 323/323 块，丢弃 0 块。汇总逐次记录预设 SHA-256、命令和延迟分布。 | `work_dirs/panthera_15000_round3_dry_run_summary.json` |
| RoboTwin 30 场景闭环（RTX 5090） | 同权重 `mxfp8`（10 步）完成 30 场：`21/30 (70.0%)` 任务成功、`13/30 (43.3%)` 物理通过（与 OpenPI 15000 配对 McNemar 均 `p = 1.0000`），闭环 TCP RTT P50 `26.87 ms`（`11.14×`）。 | `Panthera-HT_RoboTwin/work/fluxvla_rollout/20261204_pi05_15000_mxfp8_aligned_benchmark30/summary.json` |

CPU 回归与 Gate 3 的复测命令见[部署与 rollout 指南](./panthera_pi05_rollout_guide.md)。Gate 2 的 checkpoint 判定见[联合回归用例](../test/test_runners/test_panthera_serving.py#L896)。

### 5.1 RoboTwin 30 场景同权重闭环评测（RTX 5090，`mxfp8` vs OpenPI 15000）

在单卡 RTX 5090（32 GB，`sm_120`）上，使用同一份 15000 步 LoRA 源权重（`pillbottle_lora_6gpu_bs24_20261028_210555/15000`）原地合并转换为 FluxVLA 格式（812 张量内容指纹 `88fbef32aa4679eb91691739a5005c44bfa6ad94dab05981a2192a7851281af5`，与本机 `openpi_panthera_15000/model.safetensors` 逐位一致），在 `move_pillbottle_pad_panthera_single_dr_eval` 固定 30 场景清单上按 `seed=0`、`inference_seed=0`、`action_steps=10`、10 步去噪、RTC 关闭运行配对评测，并与历史 OpenPI 15000 基准逐场对照。

| 指标（30 固定场景，10 步去噪） | OpenPI 15000（原始 LoRA 基线） | FluxVLA `mxfp8` | 配对差异与统计检验 |
| --- | ---: | ---: | --- |
| 任务成功率（Task Success） | `22/30 (73.3%)` | **`21/30 (70.0%)`**（Wilson 95%：`52.1%–83.3%`） | `-3.3 pp`（18 同过 / 4 仅 OpenPI / 3 仅 MXFP8 / 5 同败，McNemar `p = 1.0000`） |
| ≤ 400 步严格口径任务成功率 | `22/30 (73.3%)`（均步 195.0 / 最大 248） | **`21/30 (70.0%)`**（均步 **193.7** / 最大 **276**，`>400` 为 0） | 与历史 `step_limit=400` 严格口径等价 |
| 物理校验通过率（Physical） | `13/30 (43.3%)` | **`13/30 (43.3%)`**（Wilson 95%：`27.4%–60.8%`） | **`0.0 pp`**（7 同过 / 6 仅 OpenPI / 6 仅 MXFP8 / 11 同败，McNemar `p = 1.0000`） |
| 闭环端到端 TCP RTT（P50 / Mean） | `299.37 / 289.73 ms`（757 次稳态） | **`26.87 / 31.49 ms`**（1,137 次稳态） | **P50 提速 `11.14×`（37.2 Hz）** / 均值提速 `9.20×` |
| 单卡空闲热态 TCP RTT（P50 / P95） | — | **`24.71 / 25.77 ms`（40.3 Hz）** | 闭环 P95 为 `55.31 ms`（与 SAPIEN 32-spp 光追共享同卡渲染） |

- **3 样本离线数值对照（对比 OpenPI 15000 参考输出 `sample_{0,1,2}`）**：`mxfp8` 平均 MAE 为 **`0.002617`**，最大绝对误差 **`0.014154`**，3 样本关节 Δ 余弦分别为 **`0.999966` / `0.999731` / `0.999714`**。
- **分瓶子型号对照（任务成功 / 物理通过）**：型号 1（6 场）OpenPI `2/1` vs MXFP8 `3/2`；型号 2（4 场）`3/3` vs `3/1`；型号 3（8 场）`7/3` vs `6/3`；型号 4（6 场）`4/0` vs `3/1`；型号 5（6 场）`6/6` vs `6/6`。
- **失败检查项统计（同一回合可多项失败）**：`collision_safe`（OpenPI 7 vs MXFP8 8）、`release_success`（5 vs 7）、`lift_success`（1 vs 3）、`object_follow_success`（1 vs 0）、`task_success`（8 vs 9）。

## 附录 A · 历史提交溯源

以下按 `main` 在 `898f75f` 时的代码记录启动、RTC 与 serving 的演进。Round 3 的加载和推理入口见当前实现。[权重加载](../fluxvla/engines/runners/serving/policy.py) · [RTC 模型](../fluxvla/models/vlas/pi05_flowmatching_inference_rtc.py)

### A.1 启动与权重加载优化

- **`7963c7b`**（2026-11-05，`[Enhance] Skip Panthera policy weight initialization`；早期分支版本 `304061e`）
  - 引入 `accelerate.init_empty_weights(include_buffers=False)`，跳过构建模型时无意义的随机权重分配与初始化（仅保留 RoPE 等非持久 buffer）。
  - 使用 `load_file(..., device='cuda:0')` 配合 `load_state_dict(..., strict=True, assign=True)` 直接将 safetensors 权重加载至 GPU，同时保留 checkpoint 混合 FP32/BF16 精度。
- **`1045c30`**（2026-11-30，`[Feat] Support RTC conditioning and checkpoint dtypes in ZMQ serving`）
  - 在 `configs/pi05/pi05_paligemma_panthera_inference.py` 中显式设置 `inference_model = dict(**model, pretrained_name_or_path=None)`，避免启动时多加载基础预训练权重；明确 `param_dtype='checkpoint'` 与 `mixed_precision_dtype='bf16'`。
  - 在统一推理层 `fluxvla/engines/runners/serving/policy.py` 中延续 `init_empty_weights(include_buffers=False)`、`assign=True` 与 `requires_grad_(False)`。
  - **细节变化**：迁移至 `serving/policy.py` 后，单文件 `.safetensors` 读取改回了 `load_file(str(ckpt_path), device='cpu')` 再迁移到目标设备，不像 `7963c7b` 那样直接加载到 `cuda:0`。

### A.2 端到端延迟隐藏：异步推理 + RTC + 离线 LoRA 合并

- **`13d9d66`**（2026-11-04，位于 `codex/main-before-perfect-304061e` / `panthera` 分支：`[Config] Add Panthera PI0.5 RTC guidance configuration`）
  - 最早的 Pi 0.5 RTC guidance 配置尝试（`async_execution=True`、`prefix_len=7`、`decay_end=14`、`use_vjp=False`）。
- **`10c2626`**（2026-11-06，`[Feat] Add asynchronous inference and RTC support for Panthera`）
  - 落地异步推理调度：拆分策略 IPC 为 `submit` / `poll`，引入动作队列缓冲、延迟预算（latency budgeting）、过期预测丢弃以及 `prefix` / `guidance` RTC，在机械臂执行旧 chunk 时后台并行推理下一段动作，隐藏单次推理耗时。
- **`5aaae5b`**（2026-11-06，`[Feat] Add acceleration-limited action smoothing for Panthera`）
  - 针对异步/RTC chunk 切换边界增加加速度受限平滑，并将 `openpi_panthera_15000_async.yaml` 设为默认部署预设。
- **`3aa1d36`**（2026-11-11，`[Feat] Add Panthera checkpoint conversion tools`）
  - 离线合并 LoRA 权重（step 30000、simdata-v2 step 4000）为标准 FluxVLA 单文件权重，消除推理期挂载 adapter 的额外开销。
  - 将 15000 async 预设调整为 `execute_steps: 15`、`rtc_method: prefix`（配合 `rtc_use_vjp: false`，省去 VJP 反向传播开销）。

### A.3 服务化与多 Worker 解耦

- **`69d15d9` / `1045c30` / `137aa23`**（2026-11-30）
  - 将 Panthera Pi 0.5 部署迁移到统一的 ZMQ serving（`fluxvla/engines/runners/serving/`），支持单 worker、分布式 `distributed_server.py` 以及 `tcp://` / `ipc://` 通信，支持把重负载推理迁到远程 GPU 服务器。
  - 在 ZMQ 协议层透传 RTC conditioning，并且仅在 `use_vjp=True` 时关闭 `torch.inference_mode`。

---

## 附录 B · Round 2 硬件瓶颈与推理实现

### B.1 Phase 0 的算子定位

| Round 1 组件 | CUDA Event 耗时 | 限制因素 |
| --- | ---: | --- |
| SigLIP 视觉编码器（双视角） | 11.06 ms | 两路图像共 512 个 patch token，视觉投影也可使用 FP8 GEMM |
| Gemma-2B 编码器 | 54.74 ms | FFN 占 **47.65 ms**。gate/up 用时 29.93 ms，旧 Triton 核同时维护两组 FP32 累加器，发生寄存器溢写。down 投影另用 17.72 ms |
| Gemma-300M 动作解码器（10 步） | **28.49 ms** | 50 个动作 token 在每步流式读取 GDDR7 中的权重。gate/up 与 down 分别用时 10.23 和 6.55 ms，分开的 QK、softmax、PV 三个注意力核合计 3.88 ms |

GeForce `sm_120` 在这些大矩阵形状上，BF16 输入、FP32 累加的吞吐上限约为 **47 TFLOP/s**，原生 FP8 Tensor Core 可达 **90 TFLOP/s 以上**。在解码器里，FP8 将同一权重矩阵的读取字节数减半，缓解小批量 GEMM 的显存带宽瓶颈。Phase 0 的 12 组 GEMM 微基准按实际调用次数加权，BF16 cuBLAS 合计 68.62 ms，tensorwise FP8 为 35.09 ms。组件计时 `work_dirs/agy_round2_events.jsonl`（第 68 行） · GEMM 微基准 `work_dirs/agy_round2_events.jsonl`（第 88 行）

### B.2 BF16 cuBLAS、Flash-GQA 与 Split-KV FlashDecoding

权重在 CPU 准备。FFN 将 `[gate, up]` 按输出通道打包，一次 GEMM 得到两个投影，再融合 GELU 与逐元素乘法。编码器用 `torch.addmm(..., out=x)` 将输出投影与残差原位相加，解码器把门控残差更新与下一次 AdaRMSNorm 合为一个核。编号 17 的末层编码器只需产出 K/V，省去 FFN 与注意力 O 投影权重共 200 MiB。计入工作缓冲的变化，Phase 1 静态张量占用净减 **188.5 MiB**。[模型与权重布局](../fluxvla/models/vlas/pi05_flowmatching_inference_rtc.py) · 静态字节核算 `work_dirs/agy_round2_events.jsonl`（第 143 行）

8 个 Q 头共享 1 个 KV 头。Flash-GQA 在一次遍历中用 online softmax 更新行最大值、归一化和与加权 V，省去完整 logits 和概率矩阵的显存往返。`head_dim=256` 的累加器分为 **2 × 128** 常驻寄存器，生产形状的 `ptxas` 汇编记录为 **0 字节 spill load/store**。50 个解码 token 展开为 400 个 Q 行。每块处理 16 行，再把 KV 切成 4 段，得到 **25 × 4** 的并行网格，随后合并各段的 softmax 统计量与输出。[pi05_fast_ops.py](../fluxvla/ops/triton/pi05_fast_ops.py) · 编译与 Split-KV 验证 `work_dirs/agy_round2_events.jsonl`（第 252 行）

### B.3 Blackwell FP8 的逐 token、逐输出通道缩放

若整张激活或权重共用一个量化尺度，少数 token 或通道的极值会拉大其余元素的量化间距。Phase 2 在同一 15k checkpoint 上比较三段网络全量化的原型，单尺度方案的 prefix 关节 Δ 余弦为 **0.975207**（约 0.9752），改为逐 token 激活尺度 `s_x`、逐输出通道权重尺度 `s_w` 后达到 **0.998487**。量化方案对照 `work_dirs/agy_round2_events.jsonl`（第 202 行）

实现将两组尺度提出 GEMM。CPU 把权重量化为 `float8_e4m3fn`，按输出通道存储，以转置视图提供列主序的 `W_fp8_col`。Norm 或 GELU 核在生成激活时写出 `X_fp8` 和每个 token 的尺度。矩阵乘使用单位标量 `scale_a=scale_b=1` 和预分配输出，保留 Blackwell 原生 tensorwise Tensor Core 路径。[权重量化与 _scaled_mm 调用](../fluxvla/models/vlas/pi05_flowmatching_inference_rtc.py)

```text
X @ W ≈ diag(s_x) @ _scaled_mm(X_fp8, W_fp8_col, 1, 1) @ diag(s_w)
```

`torch._scaled_mm(..., out=raw)` 写出 BF16 中间结果。后续融合的 Triton 核以行、列广播恢复尺度，同时完成反量化、偏置、残差、GELU 或下一次归一化，不用构造对角矩阵。集成后的 FP8 Full 在最终 Gate 3 测得 CUDA Graph **52.07 ms**、稳态显存 **3.90 GiB**，native prefix 对 Eager 10 的 7D / 关节 Δ 余弦为 **0.999975 / 0.996160**。因此 **0.996160–0.998487** 的两端分别来自最终后端与量化原型。[融合算子](../fluxvla/ops/triton/pi05_fast_ops.py) · 最终基准 `work_dirs/panthera_15000_pi05_round2_bench.md`

### B.4 主机预处理与本机 ZMQ IPC

未压缩数组使用 `__raw_ndarray__`。编码端通过 `memoryview` 传递连续字节，在 MessagePack 中保留 dtype 和 shape，省去逐数组的 `.npy` 头。解码端以 `np.frombuffer` 零拷贝构造数组视图，兼容原有 `__ndarray__` 消息。按两位小数的表值，用 IPC 往返均值减去 prefix 直调均值，Round 1 Legacy 约 **3.14 ms**（99.81 − 96.67），Round 2 FP8 Full 约 **1.86 ms**（57.58 − 55.72）。此差值包含编解码、传输、服务调度及两组测量间的波动。[客户端](../deploy/panthera/policy_client.py) · [序列化](../fluxvla/engines/runners/serving/serializers.py)

双相机的 PIL 等比缩放与填充直接写入同一块 CHW 输出缓冲，对原 PIL 路径的像素差为 **0**。256 项 `float32` 查找表（LUT）逐字节复现 `(x / 255) × 2 − 1`，与原归一化的差为 **0 ULP**。服务端按 CUDA stream 复用页锁定 `uint8` 缓冲，异步 DMA 上传后在 GPU 查表。每对 224 × 224 RGB 图像的上传量从 1,204,224 降至 301,056 字节（**1.20 MB → 301 KB，减少 75%**）。[PIL 与 LUT](../fluxvla/transforms/transform_images.py) · [上传路径](../fluxvla/datasets/parquet_dataset.py) · [逐位回归测试](../test/test_runners/test_panthera_serving.py)
