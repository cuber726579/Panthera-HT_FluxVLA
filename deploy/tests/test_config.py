import ast
import os
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from deploy.panthera.config import DEFAULT_CONFIG, DeployConfig, ROOT
from deploy.panthera.serve import build_serve_command

LAUNCHER = ROOT / 'deploy/scripts/panthera.sh'


@pytest.mark.parametrize('path', sorted(DEFAULT_CONFIG.parent.glob('*.yaml')))
def test_profiles_and_check_without_runtime_imports(path, tmp_path, monkeypatch):
    cfg = DeployConfig.load(path)
    assert Path(cfg.robot.robot_config).is_file()
    monkeypatch.setenv('PANTHERA_PYTHON', sys.executable)
    monkeypatch.setenv('FLUXVLA_PYTHON', '/unused')
    result = subprocess.run([LAUNCHER, 'check', '--config', os.path.relpath(path, tmp_path)],
                            cwd=tmp_path, check=True, capture_output=True, text=True)
    assert cfg.robot.robot_config in result.stdout


def test_overrides():
    cfg = DeployConfig.load(overrides=['trajectory.rtc_method=guidance', 'robot.joint_offsets=[1,2,3,4,5,6]'],
                            environ={'RTC_METHOD': 'none', 'INFERENCE_MODE': 'async', 'RTC_USE_VJP': '1',
                                     'POLICY_ENDPOINT': 'ipc:///tmp/panthera.sock'})
    assert cfg.trajectory.rtc_method == 'guidance' and cfg.trajectory.rtc_use_vjp
    assert cfg.robot.joint_offsets[-1] == 6
    assert cfg.policy.endpoint.startswith('ipc:')


@pytest.mark.parametrize('source', ['environment', 'cli'])
def test_explicit_missing_sdk_root_is_respected(tmp_path, source):
    sdk_root = tmp_path / 'custom-sdk'
    env = {'SDK_ROOT': str(sdk_root)} if source == 'environment' else {}
    overrides = [f'robot.sdk_root={sdk_root}'] if source == 'cli' else []
    with pytest.raises(FileNotFoundError) as error:
        DeployConfig.load(overrides=overrides, environ=env)
    assert Path(error.value.filename).is_relative_to(sdk_root)


@pytest.mark.parametrize('flag,count,declared,accepted', [
    (None, 7, 7, True), (None, 6, 6, False), (None, 7, 6, False), (False, 7, 7, False),
])
def test_legacy_gripper_config(tmp_path, flag, count, declared, accepted):
    sdk = yaml.safe_load(Path(DeployConfig.load().robot.robot_config).read_text())
    robot = sdk['robot']
    robot.pop('gripper_installed', None)
    if flag is not None:
        robot['gripper_installed'] = flag
    robot['param_file'] = 'motors.yaml'
    port = {'motor_num': declared, 'motor': {f'motor{i}': {'id': i} for i in range(1, count + 1)}}
    board = {'CANport_num': 1, 'CANport': {'CANport_1': port}}
    motors = {'CANboard_num': 1, 'CANboard': {'No_1_CANboard': board}}
    (tmp_path / 'motors.yaml').write_text(yaml.safe_dump({'robot': motors}))
    path = tmp_path / 'Follower.yaml'
    path.write_text(yaml.safe_dump(sdk))
    if accepted:
        assert DeployConfig.load(overrides=[f'robot.robot_config={path}']).robot.robot_config == str(path)
    else:
        with pytest.raises(ValueError, match='requires a gripper'):
            DeployConfig.load(overrides=[f'robot.robot_config={path}'])


@pytest.mark.parametrize('model,method,message', [
    ('PI05FlowMatchingRTCInference', 'guidance', 'only supports none or prefix RTC'),
    ('PI05FlowMatchingInference', 'prefix', 'does not support RTC conditioning'),
])
def test_unsupported_pi05_conditioning(model, method, message):
    with pytest.raises(ValueError, match=message):
        DeployConfig.load(overrides=[f'policy.model={model}', f'trajectory.rtc_method={method}'])


@pytest.mark.parametrize('interval,mode,model,valid', [
    (1, 'sync', 'PI05FlowMatching', True), (2, 'async', 'PI05FlowMatchingRTCInference', True),
    (0, 'async', 'PI05FlowMatchingRTCInference', False), (2, 'sync', 'PI05FlowMatchingRTCInference', False),
    (2, 'async', 'PI05FlowMatching', False)])
def test_prefill_interval(interval, mode, model, valid):
    overrides = [f'policy.model={model}', f'trajectory.inference_mode={mode}',
                 f'trajectory.prefill_interval={interval}', 'trajectory.rtc_method=none']
    if valid:
        assert DeployConfig.load(overrides=overrides).trajectory.prefill_interval == interval
    else:
        with pytest.raises(ValueError, match='prefill_interval'):
            DeployConfig.load(overrides=overrides)


@pytest.mark.parametrize('model', ['PI05FlowMatchingRTCInference', 'PI05FlowMatchingInference'])
@pytest.mark.parametrize('option', ['policy.param_dtype=bf16', 'policy.moe_backend=triton'])
def test_accelerated_pi05_precision_and_backend(model, option):
    with pytest.raises(ValueError, match='precision, denoise steps or MoE backend'):
        DeployConfig.load(overrides=[f'policy.model={model}', 'trajectory.rtc_method=none', option])


@pytest.mark.parametrize('bad', ['robot.max_torque=[99,1,1,1,1,1]', 'robot.command_velocity=2',
                                  'robot.command_acceleration=.nan', 'robot.gripper_open=200',
                                  'robot.feedback_timeout_s=1', 'robot.control_hz=true',
                                  'cameras.wrist_serial=153122074552', 'session.bogus=1',
                                  'trajectory.inference_mode=sync', 'trajectory.rtc_delay_steps=50',
                                  'policy.warmup_runs=0', 'robot.control_mode=mit',
                                  'robot.servo_hz=100', 'robot.mit_kp=[-1,1,1,1,1,1]',
                                  'robot.mit_gravity_torque_limit=[99,1,1,1,1,1]',
                                  'robot.mit_friction_vel_threshold=0'])
def test_invalid_config(bad):
    with pytest.raises(ValueError):
        DeployConfig.load(overrides=[bad])


def test_no_torch_cuda_or_model_imports():
    root = ROOT / 'deploy'
    for directory, subdirs, filenames in os.walk(root):
        if Path(directory) == root and 'runs' in subdirs:
            subdirs.remove('runs')
        for filename in filenames:
            if filename.endswith('.py'):
                _check_imports(Path(directory) / filename)
    subprocess.run([sys.executable, '-c', """
import sys
for name in ('torch','triton','cuda','cupy','fluxvla','evdev','Panthera_lib'):
    sys.modules[name] = None
from deploy.panthera import serve, config, trajectory, robot, cameras, recorder, policy_client, runner, leader, trigger, dual_control
from deploy.tools import replay_action_smoothing, export_dagger_dataset, bench_dual_arm
"""], check=True)


def _check_imports(path):
    for node in ast.walk(ast.parse(path.read_text())):
        names = ([x.name for x in node.names] if isinstance(node, ast.Import)
                 else [node.module or ''] if isinstance(node, ast.ImportFrom) else [])
        for name in names:
            assert name.split('.')[0] not in {'torch', 'cuda', 'cupy', 'triton', 'fluxvla'}, path


@pytest.mark.parametrize('runs', [1, 4, 12])
def test_positive_warmup_runs(runs):
    assert DeployConfig.load(overrides=[f'policy.warmup_runs={runs}']).policy.warmup_runs == runs


@pytest.mark.parametrize('named', [False, True])
def test_server_launcher_cli(tmp_path, monkeypatch, named):
    import json
    profile = tmp_path/'server.yaml'
    profile.write_text(yaml.safe_dump(dict(policy=dict(model='PI05FlowMatching', model_config='model.py',
                                                       statistics=None, tokenizer_root='',
                                                       checkpoint='/weights/15k/model.safetensors'))))
    # Intercept the final exec only; run the real shell, parser and YAML loader.
    hook = tmp_path/'sitecustomize.py'
    hook.write_text("import os,json\ndef capture(exe, cmd):\n"
                    " print(json.dumps([cmd,os.getenv('QWEN3VL_PATH'),os.getenv('PANTHERA_NORM_STATS')]))\n"
                    " raise SystemExit(0)\nos.execv=capture\n")
    monkeypatch.setenv('FLUXVLA_PYTHON', sys.executable)
    monkeypatch.setenv('PANTHERA_PYTHON', '/unused')
    monkeypatch.setenv('PYTHONPATH', os.pathsep.join([str(tmp_path), str(ROOT)]) if not named else str(tmp_path))
    monkeypatch.setenv('QWEN3VL_PATH', 'inherited')
    monkeypatch.delenv('PANTHERA_NORM_STATS', raising=False)
    monkeypatch.setenv('POLICY_ENDPOINT', 'tcp://localhost:7777')
    args = ['--config', profile.name, '--device', 'cuda:2', '--set', 'policy.endpoint=tcp://localhost:8000',
            '--set', 'policy.statistics=${ROOT}/stats.json',
            '--set', 'policy.tokenizer_root=/data/tokenizer'] if named else [profile.name]
    launcher = [LAUNCHER, 'serve'] if named else [sys.executable, '-m', 'deploy.panthera.serve']
    result = subprocess.run([*launcher, *args], cwd=tmp_path, check=True, capture_output=True, text=True)
    cmd, tokenizer, stats = json.loads(result.stdout.strip().splitlines()[-1])
    assert cmd[:3] == [sys.executable, '-m', 'fluxvla.engines.runners.serving.serve']
    assert cmd[cmd.index('--device')+1] == ('cuda:2' if named else 'cuda:0')
    assert cmd[cmd.index('--port')+1] == ('8000' if named else '7777')
    assert cmd[cmd.index('--config')+1] == str(ROOT/'model.py')
    if named:
        assert tokenizer == '/data/tokenizer' and stats == str(ROOT/'stats.json')
        assert f'inference.dataset.norm_stats={stats}' in cmd
        assert f'inference.dataset.transforms.2.model_path={tokenizer}' in cmd
    else:
        assert tokenizer == 'inherited' and stats is None
        assert not any('norm_stats=' in arg or 'model_path=' in arg for arg in cmd)


def test_server_command_for_lingbot_ipc():
    policy = DeployConfig.load_policy(DEFAULT_CONFIG.parent / 'lingbot_v2_panthera_30k_local.yaml',
                                      overrides=['policy.endpoint=ipc:///tmp/policy.sock'])
    command, env = build_serve_command(policy, executable='python', device='cuda:1', bind_host='localhost')
    assert command[command.index('--host') + 1] == 'ipc:///tmp/policy.sock'
    assert f'inference_model.moe_backend={policy.moe_backend}' in command
    assert env == {'QWEN3VL_PATH': policy.tokenizer_root, 'PANTHERA_NORM_STATS': policy.statistics}


@pytest.mark.parametrize('model', ['PI05FlowMatching', 'PI05FlowMatchingInference', 'PI05FlowMatchingRTCInference'])
def test_server_command_for_pi05_variants(model):
    policy = DeployConfig.load_policy(overrides=[f'policy.model={model}', 'policy.param_dtype=fp32',
                                                 'policy.denoise_steps=8', 'policy.tokenizer_root=/data/tokenizer'])
    command, env = build_serve_command(policy, executable='python', device='cuda:0')
    assert command[command.index('--dtype') + 1] == 'fp32'
    options = command[command.index('--cfg-options') + 1:]
    assert {'inference_model.num_steps=8', 'inference.param_dtype=fp32', 'inference.enable_model_dtype_cast=True',
            'inference.dataset.model_path=/data/tokenizer', 'inference.dataset.transforms.2.model_path=/data/tokenizer',
            f'inference.dataset.norm_stats={policy.statistics}'} <= set(options)
    assert env['QWEN3VL_PATH'] == '/data/tokenizer'


def _check_deploy_profile(backend, *, ipc_p95_ms, ipc_prefix, closed_loop_p95_ms, closed_loop_prefix,
                          overrides=()):
    from deploy.panthera.trajectory import DelayBudget

    cfg = DeployConfig.load(DEFAULT_CONFIG.with_name('openpi_panthera_15000_async_kernel.yaml'),
                            overrides=overrides, environ={})
    assert Path(cfg.policy.model_config).name == 'pi05_paligemma_panthera_rtc_kernel_inference.py'
    assert cfg.policy.kernel_backend == backend
    command, _ = build_serve_command(cfg.policy, executable='python', device='cuda:0')
    assert f'inference_model.kernel_backend={backend}' in command
    assert cfg.policy.endpoint == 'ipc:///tmp/panthera_pi05.sock'
    assert cfg.policy.denoise_steps == 10 and cfg.robot.control_hz == 30
    trajectory = cfg.trajectory
    assert (trajectory.inference_mode, trajectory.rtc_method) == ('async', 'prefix')
    assert trajectory.execute_steps == 15
    assert (trajectory.rtc_initial_delay_s, trajectory.rtc_margin_steps) == (0.060, 2)
    for samples, expected in (((), 4), ((ipc_p95_ms / 1000,), ipc_prefix),
                              ((closed_loop_p95_ms / 1000,), closed_loop_prefix)):
        budget = DelayBudget(cfg.robot.control_hz, trajectory.rtc_initial_delay_s, trajectory.rtc_margin_steps,
                             trajectory.rtc_delay_steps, warmup=samples)
        assert budget.steps() == expected


# Round 3 SHM IPC and asynchronous 300-command P95, in milliseconds.
def test_mxfp8_default_deploy_profile():
    _check_deploy_profile('mxfp8', ipc_p95_ms=42.778771405573934, ipc_prefix=4,
                          closed_loop_p95_ms=48.1590740266256, closed_loop_prefix=4)


def test_cublas_deploy_profile():
    _check_deploy_profile('cublas', ipc_p95_ms=83.64, ipc_prefix=5,
                          closed_loop_p95_ms=87.86, closed_loop_prefix=5,
                          overrides=('policy.kernel_backend=cublas',))


def test_fp8_deploy_profile():
    _check_deploy_profile('fp8', ipc_p95_ms=51.617486705072224, ipc_prefix=4,
                          closed_loop_p95_ms=56.59530212869868, closed_loop_prefix=4,
                          overrides=('policy.kernel_backend=fp8',))


def test_nvfp4_deploy_profile():
    _check_deploy_profile('nvfp4', ipc_p95_ms=35.78130380483344, ipc_prefix=4,
                          closed_loop_p95_ms=40.861515677534044, closed_loop_prefix=4,
                          overrides=('policy.kernel_backend=nvfp4',))


@pytest.mark.parametrize('backend', ['', 'cublas', 'triton_legacy', 'fp8', 'fp8_prefill', 'mxfp8', 'nvfp4'])
def test_rtc_kernel_backend_serve_override(backend):
    policy = DeployConfig.load_policy(overrides=[
        'policy.model=PI05FlowMatchingRTCInference', f'policy.kernel_backend={backend}'])
    command, _ = build_serve_command(policy, executable='python', device='cuda:1')
    assert [arg for arg in command if arg.startswith('inference_model.kernel_backend=')] == (
        [f'inference_model.kernel_backend={backend}'] if backend else [])


@pytest.mark.parametrize('load', [DeployConfig.load, DeployConfig.load_policy])
@pytest.mark.parametrize(('model', 'backend'), [
    ('PI05FlowMatchingRTCInference', 'unknown'), ('PI05FlowMatching', 'fp8'),
    ('PI05FlowMatchingInference', 'cublas'), ('LingBotVLAV2', 'fp8_prefill')])
def test_invalid_rtc_kernel_backend(load, model, backend):
    with pytest.raises(ValueError, match='kernel_backend'):
        load(overrides=[f'policy.model={model}', f'policy.kernel_backend={backend}'])


def test_benchmark_parity_uses_joint_deltas_and_the_supplied_prefix():
    import numpy as np
    from scripts import benchmark_panthera_pi05 as bench

    state = np.full(7, 10., np.float32)
    previous = np.tile(state, (50, 1))
    candidate, reference = previous.copy(), previous.copy()
    candidate[5:, :6] += 0.5
    reference[5:, :6] -= 0.5
    metrics = bench.parity({'native_seed': {'prefix': candidate}}, {'native_seed': {'prefix': reference}},
                           state, previous)['native_seed']['prefix']
    assert metrics['raw_7d']['cosine'] > 0.99
    assert metrics['joint_deltas_6d']['cosine'] == pytest.approx(-1)
    assert metrics['raw_7d']['mae'] == pytest.approx(45 * 6 / (50 * 7))
    assert metrics['raw_7d']['max_abs_diff'] == 1
    assert metrics['prefix_lock_error'] == 0
    candidate[1, 6] += 0.25
    assert bench.parity({'x': {'prefix': candidate}}, {'x': {'prefix': reference}},
                        state, previous)['x']['prefix']['prefix_lock_error'] == 0.25


def test_benchmark_older_policy_timing_and_step_fallback(monkeypatch):
    from types import SimpleNamespace

    import numpy as np
    from scripts import benchmark_panthera_pi05 as bench

    def cpu_timer(device, call, *args, **kwargs):
        return call(*args, **kwargs), .1

    chunk = np.zeros((50, 7), np.float32)
    policy = SimpleNamespace(vla=SimpleNamespace(num_steps=10), metadata={'model': 'PI05FlowMatching'},
                             predict_action=lambda obs, **kwargs: (chunk, .02))
    monkeypatch.setattr(bench, 'timed', cpu_timer)
    measured = bench.direct(policy, {}, None, 'cpu', warmup=1, runs=2)
    assert measured['latency']['samples_s'] == [.1, .1]
    assert measured['latency']['prefix_len_30hz'] == 5
    assert measured['stages']['preprocess_s'] is None and measured['stages']['postprocess_s'] is None
    assert measured['stages']['model_infer_s']['mean_ms'] == 20
    assert measured['stages']['total_s']['mean_ms'] == 100
    assert bench.update_steps(policy, 5) == 'num_steps' and policy.vla.num_steps == 5
    policy.metadata['model'] = 'PI05FlowMatchingRTCInference'
    assert bench.update_steps(policy, 8) is None and policy.vla.num_steps == 5
    policy.vla.set_num_steps = lambda steps: setattr(policy.vla, 'num_steps', steps)
    assert bench.update_steps(policy, 8) == 'set_num_steps' and policy.vla.num_steps == 8


def test_benchmark_five_backend_reports(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    from unittest.mock import MagicMock, Mock

    import numpy as np
    from scripts import benchmark_panthera_pi05 as bench

    monkeypatch.chdir(tmp_path)
    for preset in ('eager', 'kernel', 'fp8'):
        path = tmp_path / f'{preset}.yaml'
        model = 'PI05FlowMatching' if preset == 'eager' else 'PI05FlowMatchingRTCInference'
        profile = dict(model=model, model_config=str(path), checkpoint=str(path), denoise_steps=3)
        path.write_text(yaml.safe_dump({'policy': profile}))
    monkeypatch.setattr(sys, 'argv', ['benchmark', '--eager-config', 'eager.yaml', '--kernel-config', 'kernel.yaml',
                                     '--fp8-config', 'fp8.yaml', '--device', 'cuda:1', '--runs', '2', '--warmup', '0',
                                     '--sweep-steps', '10', '4', '--output', 'report.json', '--markdown', 'report.md'])
    backends = {'Eager': '', 'Kernel (Triton Legacy)': 'triton_legacy', 'Kernel (BF16 cuBLAS)': 'cublas',
                'Kernel (FP8 Prefill)': 'fp8_prefill', 'Kernel (FP8 Full)': 'fp8'}
    graphs = {backend: Mock() for backend in backends.values() if backend}
    lifecycle = []

    def load_cpu_policy(profile, device):
        lifecycle.append(profile.kernel_backend)
        offset = list(backends.values()).index(profile.kernel_backend)
        vla = SimpleNamespace(num_steps=profile.denoise_steps, _cuda_graph=graphs.get(profile.kernel_backend))
        vla.set_num_steps = lambda steps: setattr(vla, 'num_steps', steps)

        def predict(obs, *, seed, rtc):
            chunk = np.full((bench.HORIZON, 7), offset + vla.num_steps, np.float32)
            if rtc:
                chunk[:rtc['prefix_len']] = rtc['actions'][:rtc['prefix_len']]
            return chunk, .01

        policy = SimpleNamespace(vla=vla, predict_action=predict, metadata={'model': profile.model})
        return policy, dict(build_and_prepare_s=.1, prepare_for_inference_s=None)

    cuda = MagicMock()
    cuda.is_available.return_value = True
    cuda.get_device_name.return_value = 'CPU test double'
    cuda.Event.return_value.elapsed_time.return_value = 12.5  # CUDA events return milliseconds.
    device = SimpleNamespace(type='cuda', index=1)
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(device=lambda value: device, cuda=cuda,
                                                              version=SimpleNamespace(cuda='mock'), __version__='mock'))
    monkeypatch.setattr(bench, 'load_policy', load_cpu_policy)
    monkeypatch.setattr(bench, 'clear_device', lambda device: lifecycle.append('clear'))
    memory = dict(allocated_bytes=0, peak_allocated_bytes=0, reserved_bytes=0)
    monkeypatch.setattr(bench, 'memory', lambda device: memory)
    timing = bench.latency_stats([.01, .02])
    monkeypatch.setattr(bench, 'round_trip', lambda *args: dict(latency=timing))
    resize = dict(backends={name: dict(resize=timing, resize_and_normalize=timing) for name in ('PIL', 'CV2')},
                  iterations=2, normalized_mean_abs_diff=0, normalized_max_abs_diff=0)
    monkeypatch.setattr(bench, 'benchmark_resize', lambda obs: resize)
    bench.main()

    report = json.loads((tmp_path / 'report.json').read_text())
    markdown = (tmp_path / 'report.md').read_text()
    assert report['protocol']['fp8_config'] == str(tmp_path / 'fp8.yaml')
    assert list(report['models']) == list(backends)
    assert lifecycle[::2] == ['clear'] * 6 and lifecycle[1::2] == list(backends.values())
    cuda.Event.assert_called_with(enable_timing=True)
    assert 'CUDA Graph mean ms' in markdown
    eager_table = markdown.split('## Parity against Eager 10\n')[1].split('\n## ')[0]
    for offset, (name, backend) in enumerate(backends.items()):
        model = report['models'][name]
        assert model['profile']['denoise_steps'] == 10 and model['profile']['kernel_backend'] == backend
        if backend in ('fp8_prefill', 'fp8'):
            assert model['profile']['model_config'] == str(tmp_path / 'fp8.yaml')
        assert set(model['direct']) == {'none', 'prefix'} and set(model['zmq']) == {'tcp', 'ipc'}
        if backend:
            assert graphs[backend].replay.call_count == 2
            assert model['cuda_graph_replay']['samples_s'] == [.0125, .0125]
            assert model['parity_vs_eager_10']['native_seed']['none']['raw_7d']['mae'] == offset
            for source in ('native_seed', 'shared_noise'):
                for mode in ('none', 'prefix'):
                    assert f'| {name} | {source} | {mode} |' in eager_table
        else:
            assert model['cuda_graph_replay'] is None
        if backend in ('cublas', 'fp8_prefill', 'fp8'):
            assert model['parity_vs_legacy_10']['shared_noise']['none']['raw_7d']['mae'] == offset - 1
        steps = [10, 4] if backend in ('cublas', 'fp8') else []
        assert [row['denoise_steps'] for row in model['sweep']] == steps
        assert (f'## Denoise Steps Pareto Sweep — {name}\n' in markdown) == bool(steps)
        for row in model['sweep']:
            change = row['denoise_steps'] - 10
            assert row['parity_vs_self_10'] == row['parity_vs_kernel_10']
            assert row['parity_vs_self_10']['native_seed']['none']['raw_7d']['mae'] == abs(change)
            assert row['parity_vs_eager_10']['native_seed']['none']['raw_7d']['mae'] == abs(offset + change)


def test_benchmark_round3_reports(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import numpy as np
    from scripts import benchmark_panthera_pi05 as bench, benchmark_panthera_round3 as round3

    monkeypatch.chdir(tmp_path)
    presets = ('eager', 'kernel', 'fp8', 'mxfp8', 'nvfp4')
    for key in presets:
        path = tmp_path / f'{key}.yaml'
        model = 'PI05FlowMatching' if key == 'eager' else 'PI05FlowMatchingRTCInference'
        path.write_text(yaml.safe_dump({'policy': dict(model=model, model_config=str(path), checkpoint=str(path))}))
    argv = ['benchmark', '--runs', '2', '--warmup', '0', '--sweep-steps', '10', '8', '6',
            '--output', 'report.json', '--markdown', 'report.md']
    for key in presets:
        argv.extend([f'--{key}-config', f'{key}.yaml'])
    monkeypatch.setattr(sys, 'argv', argv)
    backends = ['', 'triton_legacy', 'cublas', 'fp8_prefill', 'fp8', 'mxfp8', 'nvfp4']
    timings = bench.latency_stats([.008, .012])
    memory = dict(allocated_bytes=1024, peak_allocated_bytes=2048, reserved_bytes=4096)
    instructions = {row['task_description']: n for n, row in round3.prompt_fixtures(bench.make_inputs()[0]).items()}
    loaded = []

    class Dataset:
        def __call__(self, obs):
            return {'_prompt_len': instructions[obs['task_description']]}

        def _can_resize_on_gpu(self, frames):
            return True

    def load(profile, device):
        loaded.append(profile.kernel_backend)
        model = SimpleNamespace(num_steps=10, _prompt_buckets=(32, 48, 64))
        model.set_num_steps = lambda n: setattr(model, 'num_steps', n)
        ds = Dataset()

        def predict(obs, *, seed, rtc, **options):
            model._cached_prefill_bucket = next(b for b in model._prompt_buckets if b >= ds(obs)['_prompt_len'])
            actions = np.full((50, 7), backends.index(profile.kernel_backend) + model.num_steps, np.float32)
            if rtc:
                actions[:rtc['prefix_len']] = rtc['actions'][:rtc['prefix_len']]
            return actions, .01

        policy = SimpleNamespace(vla=model, dataset=ds, predict_action=predict, metadata={'model': profile.model},
                                 last_timings=dict.fromkeys(bench.STAGES, .01))
        return policy, dict(build_and_prepare_s=.1, prepare_for_inference_s=None)

    def transport(policy, profile, obs, rtc, args, kind, **options):
        size = 2000 if kind == 'shm_ipc' else 1800000
        return dict(latency=timings, wire_request_bytes=dict(mean=size), reply_ready_to_client_ms=timings,
                    action_max_abs_diff=0.)

    def worker(profile, sweep, args, eager, legacy):
        obs, rtc, sources = bench.make_inputs()
        model, _ = bench.benchmark_policy(profile, 'cuda:0', args, obs, rtc, sources, eager, legacy, sweep)
        return dict(environment=dict(device='cuda:0', gpu='test double', torch='mock', cuda='mock'), model=model)

    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(cuda=MagicMock()))
    monkeypatch.setattr(bench, 'clear_device', lambda device: None)
    monkeypatch.setattr(bench, 'memory', lambda device: memory)
    monkeypatch.setattr(bench, 'load_policy', load)
    monkeypatch.setattr(round3, 'fresh_replay', lambda policy, *a: timings if policy.metadata['model'].endswith('RTCInference') else None)
    monkeypatch.setattr(round3, 'collect_backend', worker)
    monkeypatch.setattr(round3, 'transport_measurement', transport)
    scopes = ('enc_ffn', 'enc_all_vit_ffn', 'prefill', 'prefill_decoder_gate', 'full')
    source = tmp_path / 'stage3.json'
    source.write_text(json.dumps(dict(
        selection=dict(scope_definitions={k: k for k in scopes}, nvfp4_scope='enc_ffn',
                       seed19_minimum=dict(mxfp8=.97, nvfp4=.56)),
        nvfp4_final_scopes={k: dict(fresh_timing=dict(graph=timings), worst_joint_delta_cosine=.99)
                            for k in scopes})))
    monkeypatch.setattr(round3, 'STAGE3', source)
    monkeypatch.setattr(round3, 'image_measurements', lambda *a: dict(iterations=100, normalized_mean_abs_diff=0,
        normalized_max_abs_diff=0, backends={key: dict(resize=timings, resize_and_normalize=timings, dataset=timings,
        max_uint8_diff=0, max_ulp_diff=0) for key in ('PIL', 'CV2', 'GPU PIL NCHW FP32', 'GPU PIL NHWC BF16')}))
    bench.main()
    report = json.loads((tmp_path / 'report.json').read_text())
    md = (tmp_path / 'report.md').read_text()
    assert loaded == backends
    assert [m['profile']['kernel_backend'] for m in report['models'].values()] == backends
    assert report['protocol']['mxfp8_config'] == str(tmp_path / 'mxfp8.yaml')
    assert report['protocol']['nvfp4_config'] == str(tmp_path / 'nvfp4.yaml')
    for name, model in report['models'].items():
        assert set(model['zmq']) == {'tcp', 'raw_ipc', 'shm_ipc'}
        assert model['zmq']['raw_ipc']['wire_request_bytes']['mean'] > model['zmq']['shm_ipc']['wire_request_bytes']['mean']
        for ref in ('parity_vs_eager_10', 'parity_vs_legacy_10'):
            assert model[ref]['shared_noise']['prefix']['prefix_lock_error'] == 0
        if model['profile']['kernel_backend'] in round3.SWEEP_BACKENDS:
            assert list(model['prompt_buckets']) == ['32', '37', '44', '50']
            assert model['prompt_buckets']['37']['max_abs_diff'] == model['prompt_buckets']['44']['max_abs_diff'] == 0.
            assert set(model['multi_rate']) == {'10', '6'}
            for rates in model['multi_rate'].values():
                assert set(rates) == {'full', 'reuse_vision', 'decode_only', 'interval_2'}
                for key in ('direct', 'graph'):
                    mean = (rates['full'][key]['mean_ms'] + rates['decode_only'][key]['mean_ms']) / 2
                    assert rates['interval_2'][key] == dict(mean_ms=mean, hz=1000/mean)
            assert [r['denoise_steps'] for r in model['sweep']] == [10, 8, 6]
            if name != 'Kernel (BF16 cuBLAS)':
                assert all('shm_ipc' in r for r in model['sweep'])
    waterfall = {r['id']: r for r in report['incremental_ablation']['rows']}
    assert list(waterfall)[:7] == ['base', '3A', '3B', '1', '2', '6', '7']
    assert waterfall['3B']['marginal_gain']['wire_bytes'] == 1798000
    assert waterfall['NVFP4_4_6']['parent'] == 'NVFP4_4_8'
    assert waterfall['MXFP8_5_6_interval_2']['parent'] == 'MXFP8_4_6'
    assert list(report['incremental_ablation']['nvfp4_scopes']['scopes']) == list(scopes)
    for heading in ('Multi-Rate VLM–Action Decoupling', 'Host and GPU Image Preprocessing', 'Adaptive Prompt Buckets',
                    'Denoise Sweep over Shared-Memory IPC', 'Incremental 7-Item Optimization Waterfall',
                    'Item 7 NVFP4 Scopes from Stage 3', 'Denoise Sweep Parity'):
        assert f'## {heading}\n' in md


def test_benchmark_round3_preset_discovery(tmp_path, monkeypatch):
    from scripts import benchmark_panthera_pi05 as bench

    monkeypatch.chdir(tmp_path)
    for argv, expected in [([], True), (['--fp8-config=custom.yaml'], False),
                           (['--fp8-config', 'custom.yaml', '--round3'], True),
                           (['--fp8-config', 'custom.yaml', '--nvfp4-config', 'q.yaml'], True)]:
        monkeypatch.setattr(sys, 'argv', ['benchmark', *argv])
        parsed = bench.parse_args()
        assert parsed.round3 is expected
        if not argv:
            assert parsed.fp8_config == parsed.mxfp8_config == parsed.nvfp4_config == parsed.kernel_config


def test_launcher_default_help_and_invalid_command(tmp_path, monkeypatch):
    monkeypatch.setenv('PANTHERA_PYTHON', sys.executable)
    monkeypatch.setenv('FLUXVLA_PYTHON', '/unused')
    for args, expected in [([], 'Configuration OK'), (['--help'], 'dry-run'),
                           (['dry-run', '--help'], 'dry-run'), (['rollout', '--help'], 'rollout')]:
        result = subprocess.run([LAUNCHER, *args], cwd=tmp_path, capture_output=True, text=True, check=True)
        assert expected in result.stdout
    result = subprocess.run([LAUNCHER, 'invalid'], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 2 and 'Usage:' in result.stderr and not result.stdout


def test_openwam_20k_profile_and_server_overrides():
    path = DEFAULT_CONFIG.parent / 'openwam_panthera_20k.yaml'
    cfg = DeployConfig.load(path, environ={})
    assert (cfg.trajectory.inference_mode, cfg.trajectory.horizon, cfg.trajectory.execute_steps) == ('sync', 32, 32)
    assert cfg.robot.max_target_jump == 0.75
    assert DeployConfig.load_policy(path, environ={}) == cfg.policy
    assert cfg.session.instruction == 'Pick up the pill bottle and place it on the pad.'
    assert (cfg.policy.model, cfg.policy.param_dtype, cfg.policy.dit_quant) == ('PantheraOpenWAM', 'checkpoint', 'fp8')
    assert cfg.policy.denoise_steps == 10
    policy = DeployConfig.load_policy(path, ['policy.denoise_steps=6', 'policy.dit_quant=int8'], environ={})
    command, env = build_serve_command(policy, executable='python', device='cpu')
    bundle = ROOT / 'checkpoints/panthera_openwam_20k_deploy'
    assert command[command.index('--ckpt-path') + 1] == str(bundle / 'checkpoint_deploy_bf16.safetensors')
    assert command[command.index('--config') + 1] == str(ROOT / 'configs/openwam/panthera_inference.py')
    assert 'inference_model.denoising_steps=6' in command and 'inference_model.dit_quant=int8' in command
    assert f'inference.dataset.prompt_cache_path={bundle}/prompt_embeds.pt' in command
    assert Path(policy.urdf_path) == Path(cfg.robot.sdk_root) / 'panthera_python/Panthera-HT_description/urdf/panthera_6dof.urdf'
    assert f'inference.dataset.urdf_path={policy.urdf_path}' in command
    assert f'inference.denormalize_action.urdf_path={policy.urdf_path}' in command
    assert env['PANTHERA_NORM_STATS'] == str(bundle / 'normalization_stats.npy')
    assert f'inference.dataset.norm_stats={env["PANTHERA_NORM_STATS"]}' in command
    with pytest.raises(ValueError, match='dit_quant'):
        DeployConfig.load_policy(path, ['policy.dit_quant=bad'])


def test_openwam_remote_urdf_overrides(tmp_path):
    profile = DEFAULT_CONFIG.parent / 'openwam_panthera_20k.yaml'
    env_path, cli_path = tmp_path / 'env.urdf', tmp_path / 'cli.urdf'
    env = {'SDK_ROOT': str(tmp_path / 'missing-sdk'), 'PANTHERA_OPENWAM_URDF': str(env_path)}
    for overrides, expected in [([], env_path), ([f'policy.urdf_path={cli_path}'], cli_path)]:
        policy = DeployConfig.load_policy(profile, overrides, environ=env)
        assert Path(policy.urdf_path) == expected
        command, _ = build_serve_command(policy, executable='python', device='cpu')
        assert f'inference.dataset.urdf_path={expected}' in command
        assert f'inference.denormalize_action.urdf_path={expected}' in command
    assert DeployConfig.load_policy(DEFAULT_CONFIG, environ=env).urdf_path is None


@pytest.mark.parametrize('field', ['prompt_cache', 'urdf_path'])
@pytest.mark.parametrize('load', [DeployConfig.load, DeployConfig.load_policy])
def test_openwam_paths_rejected_on_other_models(field, load):
    with pytest.raises(ValueError, match=field):
        load(DEFAULT_CONFIG, [f'policy.{field}=asset'], environ={})
