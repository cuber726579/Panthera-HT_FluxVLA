import ast
import os
from pathlib import Path
import subprocess
import sys

import pytest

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
    import yaml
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


def test_launcher_default_help_and_invalid_command(tmp_path, monkeypatch):
    monkeypatch.setenv('PANTHERA_PYTHON', sys.executable)
    monkeypatch.setenv('FLUXVLA_PYTHON', '/unused')
    for args, expected in [([], 'Configuration OK'), (['--help'], 'dry-run'),
                           (['dry-run', '--help'], 'dry-run'), (['rollout', '--help'], 'rollout')]:
        result = subprocess.run([LAUNCHER, *args], cwd=tmp_path, capture_output=True, text=True, check=True)
        assert expected in result.stdout
    result = subprocess.run([LAUNCHER, 'invalid'], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 2 and 'Usage:' in result.stderr and not result.stdout
