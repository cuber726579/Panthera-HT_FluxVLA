# Panthera PI0.5 15k 部署与 rollout 指南

在两个 Bash 终端中分别启动策略服务和控制端。以下命令从 FluxVLA 仓库内执行。策略服务使用 `fluxvla` 环境，控制端使用 `panthera` 环境。自定义安装可通过 `FLUXVLA_PYTHON` 和 `PANTHERA_PYTHON` 指定解释器。控制端需要能读取 Panthera SDK 的 `panthera_python/robot_param/Follower.yaml`，可用 `SDK_ROOT` 指定 SDK 根目录。[启动脚本](../deploy/scripts/panthera.sh) · [配置加载](../deploy/panthera/config.py)

## 选择预设

五份异步预设共用 `checkpoints/openpi_panthera_15000/model.safetensors`、同目录的 tokenizer 和 `checkpoints/dataset_statistics.json`。默认均以 30 Hz 控制，使用 10 步去噪、50 × 7 动作块、prefix RTC、2 步余量和 `prefill_interval=1`。启动脚本默认选择 Eager。

| 部署预设 | 模型配置 | 后端 | 默认传输 | `execute_steps` | 先验（s）/ 初始前缀（步） |
| --- | --- | --- | --- | --- | --- |
| [openpi_panthera_15000_async.yaml](../deploy/configs/openpi_panthera_15000_async.yaml) | [pi05_paligemma_panthera_inference.py](../configs/pi05/pi05_paligemma_panthera_inference.py) | Eager | TCP | 15 | 0.25 / 10 |
| [openpi_panthera_15000_async_kernel.yaml](../deploy/configs/openpi_panthera_15000_async_kernel.yaml) | [pi05_paligemma_panthera_rtc_kernel_inference.py](../configs/pi05/pi05_paligemma_panthera_rtc_kernel_inference.py) | `cublas` | SHM IPC | 10 | 0.105 / 6 |
| [openpi_panthera_15000_async_fp8.yaml](../deploy/configs/openpi_panthera_15000_async_fp8.yaml) | [pi05_paligemma_panthera_rtc_fp8_inference.py](../configs/pi05/pi05_paligemma_panthera_rtc_fp8_inference.py) | `fp8` | SHM IPC | 8 | 0.060 / 4 |
| [openpi_panthera_15000_async_mxfp8.yaml](../deploy/configs/openpi_panthera_15000_async_mxfp8.yaml) | [pi05_paligemma_panthera_rtc_mxfp8_inference.py](../configs/pi05/pi05_paligemma_panthera_rtc_mxfp8_inference.py) | `mxfp8` | SHM IPC | 8 | 0.060 / 4 |
| [openpi_panthera_15000_async_nvfp4.yaml](../deploy/configs/openpi_panthera_15000_async_nvfp4.yaml) | [pi05_paligemma_panthera_rtc_nvfp4_inference.py](../configs/pi05/pi05_paligemma_panthera_rtc_nvfp4_inference.py) | `nvfp4` | SHM IPC | 8 | 0.060 / 4 |

- **MXFP8** 适合优先考虑动作一致性的部署。RTX 5060 Ti 上，10 步 prefix 直调均值为 41.95 ms，模拟闭环异步 P95 为 48.16 ms。
- **NVFP4** 的对应值为 34.91 ms 和 40.86 ms。它的 FFN 旋转参数按 `seed=7` 校准，独立 `seed=19` 的最低关节 Δ 余弦为 0.558927，同一对照下 MXFP8 为 0.971941。实机任务成功率仍待验证。[各轮基准、七项瀑布与验收结果](./panthera_pi05_inference_status.md)
- Eager 默认使用本地 TCP，四份 Kernel 预设默认使用本机 `ipc:///tmp/panthera_pi05.sock` 和共享内存。复测 Triton Legacy 时选 cuBLAS 预设并添加 `--set policy.kernel_backend=triton_legacy`。复测 FP8 Prefill 时选 FP8 预设并添加 `--set policy.kernel_backend=fp8_prefill`，此时动作解码器保留 BF16。[服务参数映射](../deploy/panthera/serve.py)

## 启动服务与控制端

在两个终端各运行一次下列配置，保持预设和覆盖参数一致。`execute_steps` 控制重新规划的名义间隔，例如 MXFP8 在 30 Hz 下每 8 步重算一次。`policy.denoise_steps` 控制每个动作块的去噪迭代次数，可选下面的一个步数覆盖项。`trajectory.prefill_interval=2` 让异步 Kernel 在完整预填充与仅解码间交替。复现 Gate 4 的交替模式时保留 10 步，选择 MXFP8 或 NVFP4。

```bash
cd "$(git rev-parse --show-toplevel)"
cfg=deploy/configs/openpi_panthera_15000_async_mxfp8.yaml
opts=()
# opts+=(--set policy.denoise_steps=8)
# opts+=(--set policy.denoise_steps=6)
# opts+=(--set trajectory.prefill_interval=2)
```

**终端 1** 检查配置，随后启动策略服务。单卡默认使用 GPU 0，多卡可将 `PANTHERA_GPU_UUID` 设为目标卡的 UUID。

```bash
bash deploy/scripts/panthera.sh check --config "$cfg" "${opts[@]}"
CUDA_VISIBLE_DEVICES="${PANTHERA_GPU_UUID:-0}" \
  bash deploy/scripts/panthera.sh serve --config "$cfg" "${opts[@]}" --device cuda:0
```

**终端 2** 使用模拟相机和模拟机械臂运行 300 个控制步。

```bash
bash deploy/scripts/panthera.sh dry-run --config "$cfg" "${opts[@]}" \
  --set robot.simulated=true --set cameras.simulated=true \
  --set session.max_steps=300 --set recorder.save_observations=false
```

每次运行写入独立的 `deploy/runs/<时间戳>_dry-run/`。在 `rollout.jsonl` 中查看 `command` 数、`prediction` 的接受状态和 `prefix_len`，在 `parameters.json` 中核对实际参数。历史 Gate 4 的十次运行、命令和汇总见 `work_dirs/panthera_15000_round3_dry_run_summary.json`。

**实机 rollout** 沿用终端 1 的服务。在终端 2 确认已接入预设指定的机械臂和双相机，执行下列命令。交互终端在回合结束后提示复位场景，按 Enter 可开始下一回合，输入 `q` 退出。[控制循环](../deploy/panthera/runner.py) · [轨迹与延迟预算](../deploy/panthera/trajectory.py)

```bash
bash deploy/scripts/panthera.sh rollout --config "$cfg" "${opts[@]}"
```

## 复测基准与回归

复测 Gate 3 前先结束同卡策略服务。在仓库根目录运行以下命令，七个后端依次加载，预热 5 次并测量 30 次。每次复测写入新的 JSON 和同名 Markdown。若本地已有 `work_dirs/round3_logs/stage3_ablation.json` 和 `work_dirs/round3_logs/stage4_closed_loop_poll.json`，报告还会附上 NVFP4 量化范围和成对轮询记录。[基准入口](../scripts/benchmark_panthera_pi05.py) · [Round 3 测量实现](../scripts/benchmark_panthera_round3.py)

```bash
mkdir -p work_dirs
out=$(mktemp --suffix=.json work_dirs/panthera_round3_repeat.XXXXXXXX)
CUDA_VISIBLE_DEVICES="${PANTHERA_GPU_UUID:-0}" \
  conda run -n fluxvla python scripts/benchmark_panthera_pi05.py \
  --round3 --eager-config deploy/configs/openpi_panthera_15000_async.yaml \
  --kernel-config deploy/configs/openpi_panthera_15000_async_kernel.yaml \
  --fp8-config deploy/configs/openpi_panthera_15000_async_fp8.yaml \
  --mxfp8-config deploy/configs/openpi_panthera_15000_async_mxfp8.yaml \
  --nvfp4-config deploy/configs/openpi_panthera_15000_async_nvfp4.yaml \
  --device cuda:0 --warmup 5 --runs 30 --sweep-steps 10 8 6 5 4 \
  --output "$out" --markdown "${out%.json}.md"
```

在仓库根目录运行两个 CPU 回归套件。原生 Blackwell 和 CUDA Graph 捕获用例需要可见 GPU。

```bash
CUDA_VISIBLE_DEVICES="" conda run -n panthera python -m pytest -q deploy/tests
CUDA_VISIBLE_DEVICES="" conda run -n fluxvla python -m pytest -q test/test_models/test_pi05_rtc_kernel_unit.py
```

复现完整 Gate 2 时，在可见 GPU 的 `fluxvla` 环境中联合运行部署、内核和 serving 套件。对应预设的 checkpoint 要位于本机。[部署配置测试](../deploy/tests/test_config.py) · [异步会话测试](../deploy/tests/test_session.py) · [内核单测](../test/test_models/test_pi05_rtc_kernel_unit.py) · [checkpoint 判定](../test/test_runners/test_panthera_serving.py#L896)

```bash
conda run -n fluxvla python -m pytest -q deploy/tests test/test_models/test_pi05_rtc_kernel_unit.py \
  test/test_runners/test_panthera_serving.py
```

## 实现位置

| 运行阶段 | 入口 |
| --- | --- |
| 策略加载、提示分桶与缓存复用 | [推理策略](../fluxvla/engines/runners/serving/policy.py) · [RTC 模型与 CUDA Graph](../fluxvla/models/vlas/pi05_flowmatching_inference_rtc.py) |
| 图像缩放、归一化与上传 | [PIL 系数与 LUT](../fluxvla/transforms/transform_images.py) · [推理数据集](../fluxvla/datasets/parquet_dataset.py) |
| Flash-GQA 与低精度 GEMM | [Triton 算子](../fluxvla/ops/triton/pi05_fast_ops.py) · [Blackwell 权重打包](../fluxvla/ops/triton/pi05_block_weights.py) |
| ZMQ、共享内存与轮询 | [控制端](../deploy/panthera/policy_client.py) · [序列化](../fluxvla/engines/runners/serving/serializers.py) · [策略服务](../fluxvla/engines/runners/serving/zmq_server.py) |
