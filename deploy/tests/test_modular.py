"""Contracts shared by built-in and third-party deployment adapters."""
import ast
from contextlib import closing, nullcontext
from dataclasses import fields
from graphlib import TopologicalSorter
from importlib.util import resolve_name
import json
import time
from unittest.mock import Mock

import numpy as np
import pytest
import yaml

from deploy.cameras import CameraRegistry, SimulatedStream
from deploy.control.dual_arm import DualArmController
from deploy.control.process import RobotProcess
from deploy.control.single_arm import SingleArmController
from deploy.core.config import CONFIGS_DIR, ROOT, CalibrationConfig, DeployConfig, RobotConfig
from deploy.core.policy_client import PolicyClient
from deploy.core.runner import run
from deploy.core.serve import policy_overrides
from deploy.core.trajectory import JointMapping, SafetyProjector, TeleopProjector, TrajectoryBuffer
from deploy.core.types import ArmState, CameraFrame, JointLimits, MITParams, RobotSpec
from deploy.policies import PolicyRegistry
from deploy.robots import RobotRegistry
from deploy.robots.panthera.leader import SimulatedLeaderBackend
from deploy.tests.test_session import Loopback
from deploy.tools.metadata import EpisodeMetadata


BASE = CONFIGS_DIR / 'base'
MODEL = CONFIGS_DIR / 'model'
LOCAL = CONFIGS_DIR / 'local'


def assert_expanded(obj):
    if isinstance(obj, dict):
        assert 'base' not in obj and 'extra' not in obj and '_options' not in obj
        for value in obj.values():
            assert_expanded(value)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            assert_expanded(value)


@pytest.mark.parametrize('path', sorted(MODEL.glob('*.yaml')))
def test_model_templates_are_clean_and_portable(path):
    text = path.read_text()
    for forbidden in ('~/project', '/home/', '/data/', '153122074552', '260522273111'):
        assert forbidden not in text
    raw = yaml.safe_load(text)
    for key in ('checkpoint', 'statistics', 'tokenizer_root'):
        assert str(raw['policy'][key]).startswith('path/to/')
    cfg = DeployConfig.load(path, environ={})
    assert DeployConfig.load_policy(path, environ={}) == cfg.policy
    for group in ('robot', 'policy', 'cameras', 'trajectory', 'dagger'):
        if group == 'dagger' and not cfg.dagger.enabled:
            continue
        assert next(iter(raw[group].items())) == ('base', f'../base/{group}.yaml')
    expanded = cfg.to_dict()
    assert cfg == DeployConfig.from_parameters(expanded)
    assert_expanded(expanded)
    for section in (cfg, *vars(cfg).values()):
        assert 'base' not in {f.name for f in fields(section)}


def test_base_configs_have_no_machine_specific_leaks():
    for path in sorted(BASE.glob('*.yaml')):
        text = path.read_text()
        for forbidden in ('~/project', '/home/', '/data/', '153122074552', '260522273111'):
            assert forbidden not in text


def test_local_profiles_and_template_copy_workflow(tmp_path):
    assert not list(CONFIGS_DIR.glob('*.yaml'))
    for local in sorted(LOCAL.glob('*.yaml')):
        raw = yaml.safe_load(local.read_text())
        cfg = DeployConfig.load(local, environ={})
        for group in ('robot', 'policy', 'cameras', 'trajectory', 'dagger'):
            if group == 'dagger' and not cfg.dagger.enabled:
                continue
            assert next(iter(raw[group].items())) == ('base', f'../base/{group}.yaml')
        expanded = cfg.to_dict()
        assert cfg == DeployConfig.from_parameters(expanded)
        assert_expanded(expanded)
        for section in (cfg, *vars(cfg).values()):
            assert 'base' not in {f.name for f in fields(section)}

    # Copying a model template into a sibling local/ dir works with zero base-path changes.
    (tmp_path / 'base').symlink_to(BASE)
    local_dir = tmp_path / 'local'
    local_dir.mkdir()
    copied = local_dir / 'my_pi05.yaml'
    copied.write_text((MODEL / 'pi05_async.yaml').read_text().replace(
        'path/to/pi05_checkpoint/model.safetensors', '/tmp/my_ckpt/model.safetensors'))
    cfg = DeployConfig.load(copied, ['cameras.streams.cam_high.serial=111',
                                     'cameras.streams.cam_left_wrist.serial=222'], environ={})
    assert cfg.policy.checkpoint == '/tmp/my_ckpt/model.safetensors'
    assert cfg.cameras.streams['cam_high'].serial == '111' and cfg.cameras.streams['cam_left_wrist'].serial == '222'
    assert_expanded(cfg.to_dict())


def test_layers_relative_paths_removal_and_precedence(tmp_path, monkeypatch):
    (tmp_path / 'shared').mkdir()
    (tmp_path / 'shared' / 'robot.yaml').write_text("""
base: ${ROOT}/deploy/configs/base/robot.yaml
mit: {gripper_kp: 7, kp: [1, 1, 1, 1, 1, 1]}
driver: {motor_timeout_ms: 350}
""")
    (tmp_path / 'replacement.yaml').write_text('execute_steps: 3\nrtc_margin_steps: 8\n')
    path = tmp_path / 'local.yaml'
    path.write_text(f"""
robot:
  base: shared/robot.yaml
  mit: {{kp: [2, 3, 2, 3, 2, 3]}}
cameras:
  base: {BASE}/cameras.yaml
  streams:
    cam_left_wrist: null
    cam_high: {{exposure: 120}}
trajectory: {{base: missing.yaml, execute_steps: 5}}
policy: {{model: PI05FlowMatching, checkpoint: dummy}}
""")
    monkeypatch.chdir(tmp_path.parent)
    cfg = DeployConfig.load(path, ['trajectory.base=replacement.yaml', 'robot.mit.gripper_kd=0.6',
                                   'cameras.streams.cam_high.gain=15', 'policy.endpoint=tcp://localhost:80'],
                            environ={'POLICY_ENDPOINT': 'tcp://localhost:81', 'INFERENCE_MODE': 'async'})
    assert cfg.robot.mit.kp == [2, 3] * 3 and cfg.robot.mit.gripper_kp == 7
    assert cfg.robot.mit.gripper_kd == .6 and cfg.robot.driver['motor_timeout_ms'] == 350
    assert cfg.cameras.camera_keys == ('cam_high',)
    assert cfg.cameras.streams['cam_high'].serial == 'YOUR_HEAD_CAMERA_SERIAL'
    assert cfg.cameras.streams['cam_high'].gain == 15
    assert cfg.cameras.streams['cam_high'].exposure == 120
    assert cfg.trajectory.execute_steps == 5 and cfg.trajectory.rtc_margin_steps == 8
    assert cfg.trajectory.inference_mode == 'async' and cfg.policy.endpoint.endswith(':80')
    assert_expanded(cfg.to_dict())


def test_cycles_policy_only_and_reserved_keys(tmp_path):
    (tmp_path / 'a.yaml').write_text('base: b.yaml')
    (tmp_path / 'b.yaml').write_text('base: a.yaml')
    path = tmp_path / 'profile.yaml'
    path.write_text(f"""
robot: {{base: a.yaml}}
cameras: {{base: nonexistent.yaml}}
policy: {{base: {BASE}/policy.yaml, model: PI05FlowMatching, checkpoint: model}}
""")
    with pytest.raises(ValueError, match='yclic'):
        DeployConfig.load(path)
    assert DeployConfig.load_policy(path, ['robot.base=missing.yaml']).checkpoint == str(ROOT / 'model')
    with pytest.raises(ValueError, match='yclic'):
        DeployConfig.load_policy(path, ['policy.base=a.yaml'])
    with pytest.raises(ValueError, match='base'):
        DeployConfig.load_policy(path, ['policy.custom=[{base: x}]'])
    with pytest.raises(ValueError, match='_options'):
        DeployConfig.load_policy(path, ['policy._options.foo=1'])


def test_runtime_import_graph():
    paths = [p for name in ('core', 'control', 'robots', 'cameras', 'policies')
             for p in (ROOT / 'deploy' / name).rglob('*.py')]
    modules = {'.'.join(p.relative_to(ROOT).with_suffix('').parts).removesuffix('.__init__'): p for p in paths}
    graph = TopologicalSorter()
    for module, path in modules.items():
        package = module if path.stem == '__init__' else module.rpartition('.')[0]
        deps = set()
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                name = resolve_name('.' * node.level + (node.module or ''), package)
                deps.add(name)
                deps.update(name + '.' + alias.name for alias in node.names)
            elif isinstance(node, ast.Import):
                deps.update(alias.name for alias in node.names)
        assert not any(d.split('.')[0] in ('torch', 'fluxvla') or d.startswith('deploy.panthera') for d in deps)
        graph.add(module, *(deps & modules.keys()))
    assert len(list(graph.static_order())) == len(modules)


@pytest.mark.parametrize('n,g', [(7, 1), (14, 0), (12, 2)])
def test_ndof_projection_braking_and_reservations(n, g):
    robot = RobotConfig(calibration=CalibrationConfig(joint_signs=[-1]*n, joint_offsets=[0.]*n))
    mapping = JointMapping(robot, n, g)
    limits = JointLimits(-np.ones(n+g), np.ones(n+g))
    safety = SafetyProjector(robot, limits.lower[:n], limits.upper[:n], n, g)
    buffer = TrajectoryBuffer(safety, mapping, 80, horizon=20, clock=lambda: 0)
    q, v = np.zeros(n+g), np.zeros(n)
    actions = np.full((20, n+g), .5)
    res = buffer.reserve(0, 0)
    assert res.rtc_actions.shape == (0, n+g)
    assert buffer.install(res, actions, q, v, next_tick=0)
    np.testing.assert_allclose(mapping.to_policy(mapping.to_sdk(actions[0])), actions[0])
    for i in range(10):
        q, v = buffer.step(buffer.period_ns*i, q, v, q)
    assert buffer.reserve(10*buffer.period_ns, .1).rtc_actions.shape == (10, n+g)
    buffer.clear()
    for _ in range(10):
        prev = v
        q, v = buffer.step(0, q, v, q)
        assert max(abs(v-prev)) <= .05 + 1e-9
    assert not v.any()
    teleop = TeleopProjector(robot, DeployConfig.load().dagger, limits, n, g)
    q, v = teleop.project(np.full(n+g, 2.), q, v)
    assert q.shape == (n+g,) and v.shape == (n,)


class TestStream(SimulatedStream):
    __test__ = False

    def read_frame(self, timeout_ms):
        frame = super().read_frame(timeout_ms)
        return CameraFrame(frame.key, frame.rgb, dict(frame.meta, source='custom'))


@pytest.mark.parametrize('mode,count', [('dry-run', 1), ('dry-run', 3), ('teleop', 1), ('dagger', 3)])
def test_simulated_sessions_and_dynamic_metadata(tmp_path, mode, count, monkeypatch):
    monkeypatch.setattr(CameraRegistry, '_streams', CameraRegistry._streams.copy())
    CameraRegistry.register('custom', TestStream)
    dual = mode != 'dry-run'
    source = MODEL / ('pi05_dagger.yaml' if dual else 'pi05_async.yaml')
    profile = yaml.safe_load(source.read_text())
    for section in profile.values():
        if 'base' in section:
            section['base'] = str(source.parent / section['base'])
    streams = {f'rgb{i}': dict(backend='custom' if i == 0 else 'simulated', width=32+i*4,
                                height=24+i*2, fps=30+i, warmup_frames=1) for i in range(count)}
    profile['cameras']['streams'] = dict(cam_high=None, cam_left_wrist=None, **streams)
    path = tmp_path / 'session.yaml'
    path.write_text(yaml.safe_dump(profile))
    cfg = DeployConfig.load(path, ['robot.simulated=true', 'dagger.leader.simulated=true',
                                   'robot.gripper.open_on_start=false', 'dagger.trigger.backend=none',
                                   'session.max_steps=8', 'policy.compress=true',
                                   f'recorder.log_root={tmp_path}/episodes'])
    server = Loopback(cfg, on_predict=lambda _: None) if mode != 'teleop' else None
    with closing(server) if server else nullcontext():
        run(mode, cfg, interactive=False, dry_run=dual)
    directory, = (tmp_path / 'episodes').iterdir()
    params = json.loads((directory / 'parameters.json').read_text())
    assert_expanded(params)
    assert len(params['joint_limits']['lower']) == cfg.spec.total_dof
    for key, value in cfg.to_dict().items():
        assert params[key] == value
    meta = EpisodeMetadata.load(directory)
    assert meta.camera_keys == tuple(streams) and meta.joint_names == cfg.spec.joint_names
    assert meta.fps == cfg.robot.control_hz and meta.robot_type == cfg.spec.robot_type
    for key, stream in streams.items():
        frame = json.loads((directory / key / 'frames.jsonl').read_text().splitlines()[0])
        assert (directory / key / 'video.mp4').stat().st_size
        if key == 'rgb0':
            assert frame['source'] == 'custom'
        if server:
            assert all(obs[key]['__jpeg__'] for obs, _, _ in server.requests)
            archive = next((directory / 'observations').glob('*.npz'))
            with np.load(archive) as obs:
                assert obs[key].shape == (stream['height'], stream['width'], 3)


class MockPolicy:
    model_names = ('mock',)

    def default_options(self):
        return {'scale': 3}

    def resolve_options(self, data, variables, env, overridden):
        data['path'] = variables['ROOT']

    def validate(self, policy, trajectory):
        unknown = set(policy.plugin_options()) - {'scale', 'path'}
        if unknown:
            raise ValueError(f'Unknown policy options: {sorted(unknown)}')
        if policy.scale <= 0:
            raise ValueError('bad scale')

    def serve_overrides(self, policy):
        return {'scale': policy.scale}, {}


class MockFollower:
    def start(self):
        pass

    def feedback(self, target):
        return ArmState(np.zeros(8) if target is None else target.copy(), np.zeros(8), np.zeros(8))

    def send_pos_vel(self, target, velocity, homing):
        assert target.shape == (8,) and velocity.shape == (7,)

    def stop(self):
        pass


class MockRobot:
    robot_type = 'mock'

    def spec(self, robot):
        return RobotSpec('mock', 7, 1)

    def validate(self, robot, dagger):
        if len(robot.calibration.joint_signs) != 7:
            raise ValueError('bad calibration')

    def load_limits(self, robot, dagger):
        return JointLimits(-np.ones(8), np.ones(8))

    def preflight(self, robot, dagger):
        assert robot.simulated

    def create_follower(self, robot, dry_run):
        return MockFollower()


def test_extensions_without_sdk_and_dynamic_spawn(tmp_path, monkeypatch):
    for registry, adapter in [(RobotRegistry, MockRobot()), (PolicyRegistry, MockPolicy())]:
        monkeypatch.setattr(registry, '_adapters', registry._adapters.copy())
        registry.register(adapter)
    (tmp_path / 'base_mock.yaml').write_text('type: mock\nsimulated: true\ndriver: {vendor: {x: 2, y: 3}}\n')
    path = tmp_path / 'mock.yaml'
    path.write_text("""
robot:
  base: base_mock.yaml
  calibration:
    joint_signs: [1, 1, 1, 1, 1, 1, 1]
    joint_offsets: [0, 0, 0, 0, 0, 0, 0]
  driver: {vendor: {y: 4}}
policy: {model: mock, checkpoint: mock}
""")
    cfg = DeployConfig.load(path)
    assert cfg.robot.driver == {'vendor': {'x': 2, 'y': 4}}
    assert 'sdk_root' not in cfg.robot.driver and 'max_torque' not in cfg.robot.driver
    assert cfg.policy.scale == 3 and cfg.policy.path == str(ROOT)
    expanded = cfg.to_dict()
    assert_expanded(expanded)
    assert expanded['robot']['driver']['vendor'] == {'x': 2, 'y': 4} and expanded['policy']['scale'] == 3
    assert DeployConfig.from_parameters(expanded) == cfg
    run('check', cfg)
    assert policy_overrides(cfg.policy) == ({'scale': 3}, {})
    with pytest.raises(ValueError, match='bad scale'):
        DeployConfig.load_policy(path, ['policy.scale=-1'])
    with pytest.raises(ValueError, match='bad calibration'):
        DeployConfig.load(path, ['robot.calibration.joint_signs=[1]'])
    with closing(RobotProcess(cfg)) as robot:
        res, q, measured = robot.reserve(0)
        assert q.shape == measured.shape == (8,) and robot.snapshot()['velocity'].shape == (7,)
        assert robot.submit(res, np.zeros((50, 8)))
    with closing(Loopback(cfg)), closing(PolicyClient(cfg.policy, image_keys=('rgb',), action_dim=8)) as client:
        with pytest.raises(ValueError, match='warmup'):
            client.warmup({})
        client._wait = Mock(return_value={'actions': np.zeros((50, 8))})
        client.submit = Mock()
        assert len(client.warmup({})) == 2


@pytest.mark.parametrize('dual', [True, False])
def test_controller_without_ipc_holds_and_rebases(dual):
    cfg = DeployConfig.load(overrides=[f'dagger.enabled={dual}', 'robot.control_mode=mit_all'])
    adapter = RobotRegistry.get(cfg.robot.type)
    limits = adapter.load_limits(cfg.robot, cfg.dagger)
    follower = Mock()
    follower.feedback.side_effect = [np.zeros(7), None, np.zeros(7)]
    follower.v = follower.tau = np.zeros(7)
    if dual:
        leader = SimulatedLeaderBackend(cfg, False)
        ctrl = DualArmController(cfg, limits, follower, leader)
    else:
        ctrl = SingleArmController(cfg, limits, follower)
    now = time.monotonic_ns()
    ctrl.start()
    if dual:
        ctrl.handle_rpc('begin_episode', ('dagger',), now, now)
    assert ctrl.poll_feedback(True)
    ctrl.step_control(now)
    ctrl.step_servo(0, 6)
    ctrl.finish_tick(now)
    res, _, _ = ctrl.handle_rpc('reserve', (0,), now, now)
    assert ctrl.handle_rpc('submit', (res, np.full((50, 7), .2), None), now, now)
    assert not ctrl.poll_feedback(True)
    ctrl.on_stale_feedback(True)
    assert not ctrl.buffer.points and ctrl.reason == 'feedback_stale'
    follower.stop.assert_not_called()
    _, v, mit = follower.send_mit.call_args.args
    assert isinstance(mit, MITParams) and isinstance(mit.kp, tuple) and not v.any()
    assert ctrl.poll_feedback(True)
    assert not ctrl.stale and not ctrl.v.any()
    if dual:
        assert ctrl.mode == 'POLICY'
    ctrl.stop()
    follower.stop.assert_called_once()


def test_review_regressions_config_and_adapters(tmp_path):
    from deploy.cameras.base import StreamConfig
    from deploy.cameras.realsense import RealSenseStream
    from deploy.policies.base import ModelOptions
    from unittest.mock import patch

    # 1. Empty YAML section + --set <group>.base=... with ${ROOT} template.
    path = tmp_path / 'empty_section.yaml'
    path.write_text('robot:\ncameras:\npolicy: {model: PI05FlowMatching, checkpoint: dummy}\n')
    cfg = DeployConfig.load(path, [
        'robot.base=${ROOT}/deploy/configs/base/robot.yaml',
        'cameras.base=${ROOT}/deploy/configs/base/cameras.yaml',
    ])
    assert cfg.robot.type == 'panthera' and cfg.cameras.camera_keys == ('cam_high', 'cam_left_wrist')

    # 2. Unknown options (including legacy extra wrapper) are rejected across all adapters.
    with pytest.raises(ValueError, match='Unknown Panthera robot.driver options'):
        DeployConfig.load(overrides=['robot.driver.motor_timout_ms=200'])
    with pytest.raises(ValueError, match='Invalid deployment configuration'):
        DeployConfig.load(overrides=['robot.extra.motor_timeout_ms=200'])
    with pytest.raises(ValueError, match='Unknown RealSense camera options'):
        DeployConfig.load(overrides=['cameras.streams.cam_high.expsoure=100'])
    with pytest.raises(ValueError, match='Unknown RealSense camera options'):
        DeployConfig.load(overrides=['cameras.streams.cam_high.extra.exposure=100'])
    with pytest.raises(ValueError, match='Unknown policy options'):
        DeployConfig.load_policy(overrides=['policy.kernel_backned=fp8'])
    with pytest.raises(ValueError, match='Unknown policy options'):
        DeployConfig.load_policy(overrides=['policy.extra.kernel_backend=fp8'])

    # 2b. dataclasses.replace and pickle preserve nested/plugin options cleanly.
    import pickle
    from dataclasses import replace
    base_cfg = DeployConfig.load(MODEL / 'pi05_async_kernel.yaml',
                                 ['cameras.streams.cam_high.exposure=160'])
    assert base_cfg.cameras.streams['cam_high'].exposure == 160
    assert_expanded(base_cfg.to_dict())
    r2 = replace(base_cfg.robot, motion=replace(base_cfg.robot.motion, action_smoothing='none'))
    assert r2.driver['motor_timeout_ms'] == base_cfg.robot.driver['motor_timeout_ms']
    assert r2.driver['sdk_root'] == base_cfg.robot.driver['sdk_root']
    s2 = replace(base_cfg.cameras.streams['cam_high'], exposure=250)
    assert s2.exposure == 250 and s2.serial == base_cfg.cameras.streams['cam_high'].serial
    assert pickle.loads(pickle.dumps(base_cfg)) == base_cfg

    # 3. Generic ModelOptions does not inject Panthera/Qwen env vars.
    class GenericPolicy(ModelOptions):
        model_names = ('generic',)
    opts, env = GenericPolicy().serve_overrides(cfg.policy)
    assert 'PANTHERA_NORM_STATS' not in env and 'QWEN3VL_PATH' not in env

    # 4. RealSenseStream.start() stops its pipeline if sensor configuration fails.
    rs = Mock()
    sensor = Mock()
    sensor.get_active_streams.return_value = [Mock(stream_type=Mock(return_value=rs.stream.color))]
    sensor.supports.return_value = False
    pipeline = rs.pipeline.return_value
    pipeline.start.return_value.get_device.return_value.query_sensors.return_value = [sensor]
    stream = RealSenseStream('cam_high', StreamConfig(serial='123', exposure=100))
    with patch.dict('sys.modules', {'pyrealsense2': rs}):
        with pytest.raises(ValueError, match='does not support options'):
            stream.start()
    pipeline.stop.assert_called_once()
    assert stream.pipeline is None


def test_review_regressions_control_loop_and_hooks(tmp_path):
    import multiprocessing as mp
    from contextlib import contextmanager
    from deploy.control.ipc import Health, SharedStateBuffer
    from deploy.control.loop import ControlLoop
    from deploy.core.runner import SessionRunner
    from deploy.core.trigger import ScriptedTrigger
    from unittest.mock import patch

    # 1. ControlLoop holds index=0 while ctrl.q is None so first valid feedback anchors major grid,
    #    and rejects reserve RPC while a deferred state change is pending.
    poll_calls = []

    class StartupController:
        control_hz, servo_hz = 30, 180
        needs_substep_feedback = True
        transition_result = None
        q = None

        def start(self):
            pass

        def poll_feedback(self, is_control_tick):
            poll_calls.append(is_control_tick)
            if len(poll_calls) < 3:
                return False
            return True

        def on_stale_feedback(self, is_control_tick):
            pass

        def step_control(self, now_ns):
            self.q = np.zeros(7)
            return None

        def step_servo(self, sub_index, divisor):
            pass

        def finish_tick(self, now_ns):
            return self.q is not None and self.closing

        def handle_rpc(self, op, args, now_ns, next_tick):
            if op == 'close':
                self.closing = True
                return None
            return 'unexpected'

        def status(self):
            return {}

        def snapshot(self, now_ns):
            return dict(health=Health.READY)

        def stop(self):
            pass

    StartupController.closing = False
    parent, child = mp.Pipe()
    events = mp.Queue()
    shared = SharedStateBuffer(RobotSpec())
    try:
        ctrl = StartupController()
        loop = ControlLoop(ctrl, shared, child, events)
        # Exercise real ControlLoop.run(): 2 ticks where q is None must stay at index=0
        # so the 3rd tick initializes on major=True instead of waiting a full 30 Hz cycle.
        import threading
        t = threading.Thread(target=loop.run, daemon=True)
        t.start()
        deadline = time.monotonic() + 2
        while ctrl.q is None and time.monotonic() < deadline:
            time.sleep(.002)
        assert ctrl.q is not None and poll_calls[:3] == [True, True, True]
        parent.send(('close', 99, (False, False)))
        t.join(2)
        assert not t.is_alive()
        # Deferred set_mode blocks reserve RPC.
        parent.send(('set_mode', 1, ('takeover',)))
        loop._rpc(0)
        parent.send(('reserve', 2, (0.0,)))
        loop._rpc(0)
        assert parent.recv() == (2, None)
    finally:
        parent.close()
        child.close()
        events.close()
        shared.close(unlink=True)

    # 2. SingleArmController does not flash Health.READY on close finish;
    #    DualArmController tolerates leader without q on stale feedback.
    cfg = DeployConfig.load(overrides=['robot.simulated=true'])
    adapter = RobotRegistry.get('panthera')
    limits = adapter.load_limits(cfg.robot, cfg.dagger)
    f_mock = Mock()
    f_mock.feedback.return_value = np.zeros(7)
    f_mock.v = f_mock.tau = np.zeros(7)
    s_ctrl = SingleArmController(cfg, limits, f_mock, dry_run=True)
    s_ctrl.poll_feedback(True)
    s_ctrl.step_control(0)
    s_ctrl.handle_rpc('close', (False, True), 10, 10)
    assert s_ctrl.finish_tick(10) is True
    assert s_ctrl.health == Health.BRAKING

    dcfg = DeployConfig.load(overrides=['dagger.enabled=true', 'robot.simulated=true', 'dagger.leader.simulated=true'])
    dlimits = adapter.load_limits(dcfg.robot, dcfg.dagger)
    leader_no_q = Mock(spec=['start', 'feedback', 'hold_here', 'stop', 'active'])
    leader_no_q.active = True
    d_ctrl = DualArmController(dcfg, dlimits, f_mock, leader_no_q, dry_run=True)
    d_ctrl.q = d_ctrl.last_measured = np.zeros(7)
    d_ctrl.on_stale_feedback(True)
    leader_no_q.hold_here.assert_not_called()

    # 3. CollectionHook enters trigger.paused() only once per episode (covering label, flush, and prompt).
    pause_entries = []

    class CountingTrigger(ScriptedTrigger):
        @contextmanager
        def paused(self):
            pause_entries.append('enter')
            yield
            pause_entries.append('exit')

    tcfg = DeployConfig.load(
        MODEL / 'pi05_dagger.yaml',
        ['robot.simulated=true', 'cameras.simulated=true', 'dagger.leader.simulated=true',
         'robot.gripper.open_on_start=false', 'dagger.trigger.backend=none', 'session.max_steps=4',
         f'recorder.log_root={tmp_path}/runs'],
    )
    trig = CountingTrigger([(2, 'end_fail')])
    with patch('builtins.input', return_value='q'):
        SessionRunner(tcfg).run('teleop', interactive=True, dry_run=True, trigger=trig)
    assert pause_entries == ['enter', 'exit']
