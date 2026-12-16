from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from deploy.cameras import CameraHub as Cameras
from deploy.control.ipc import Health
from deploy.control.process import RobotProcess
from deploy.core.config import DeployConfig
from deploy.core.recorder import Recorder
from deploy.core.types import CAMERA_KEYS
from deploy.robots.panthera.follower import FollowerDriver, SimulatedBackend
from deploy.robots.panthera.preflight import preflight


class TracedBackend(SimulatedBackend):
    """Log stop position for normal and fault shutdown across a real spawn."""
    def __init__(self, config, dry_run, sdk):
        super().__init__(config, dry_run, sdk)
        self.path = Path(os.environ['SIM_TRACE'])
        self.q = self.initial.copy()
        self.commands = []
        self.mit_commands = []

    def send_pos_vel(self, target, velocity, homing):
        self.q = target.copy()
        self.commands.append((float(target[0]), float(velocity[0]), homing))

    def send_mit(self, target7, vel7, params):
        self.q = target7.copy()
        self.mit_commands.append((float(target7[0]), float(vel7[0]), list(params.kp), float(vel7[6])))

    def feedback(self, q):
        if self.path.with_suffix('.fault').exists():
            raise RuntimeError('simulated motor fault')
        return super().feedback(q)

    def stop(self):
        self.path.write_text(json.dumps(dict(
            q=self.q.tolist(), pid=os.getpid(), commands=self.commands, mit_commands=self.mit_commands)))


def until(condition):
    deadline = time.monotonic() + 4
    while not condition():
        if time.monotonic() > deadline:
            raise TimeoutError('Test condition not reached')
        time.sleep(.005)


@pytest.mark.parametrize('fault', [True, False])
def test_spawn_shared_memory_home_and_fault(tmp_path, monkeypatch, fault):
    cfg = DeployConfig.load(overrides=['robot.simulated=true'])
    path = tmp_path / 'trace.json'
    monkeypatch.setenv('SIM_TRACE', str(path))
    robot = RobotProcess(cfg, dry_run=True, backend_factory=TracedBackend)
    try:
        for episode in range(2):
            res, _, _ = robot.reserve(0)
            assert robot.submit(res, np.tile([.2]*6 + [.9], (50, 1)))
            until(lambda: robot.snapshot()['cursor'] >= 4)
            if episode == 0:
                robot.home()
                st = robot.snapshot()
                assert st['cursor'] == 0 and st['health'] == Health.READY
                np.testing.assert_allclose(st['last_target'][:6], 0, atol=1e-9)
            elif fault:
                path.with_suffix('.fault').touch()
                until(lambda: not robot.process.is_alive())
                with pytest.raises(RuntimeError, match='motor fault'):
                    robot.snapshot()
    finally:
        if fault and path.with_suffix('.fault').exists():
            with pytest.raises(RuntimeError, match='motor fault'):
                robot.close()
        else:
            robot.close()
    trace = json.loads(path.read_text())
    assert trace['pid'] != os.getpid()
    assert (max(abs(np.array(trace['q'][:6]))) > .001) == fault



def test_single_arm_mit_all_and_pos_vel_modes(tmp_path, monkeypatch):
    # 1. Verify default 180Hz mit_all uses send_mit with 6x linear sub-step interpolation and homes cleanly.
    cfg = DeployConfig.load(overrides=['robot.simulated=true', 'robot.control_mode=mit_all', 'robot.servo_hz=180'])
    mit_path = tmp_path / 'mit_trace.json'
    monkeypatch.setenv('SIM_TRACE', str(mit_path))
    robot = RobotProcess(cfg, dry_run=True, backend_factory=TracedBackend)
    try:
        robot.open_gripper()
        assert robot.snapshot()['last_target'][6] == pytest.approx(cfg.robot.gripper.open)
        res, _, _ = robot.reserve(0)
        assert robot.submit(res, np.tile([.2]*6 + [.9], (50, 1)))
        until(lambda: robot.snapshot()['cursor'] >= 6)
        events = list(robot.drain_events())
        robot.home()
        st = robot.snapshot()
        assert st['cursor'] == 0 and st['health'] == Health.READY
        np.testing.assert_allclose(st['last_target'][:6], 0, atol=1e-9)
    finally:
        robot.close()
    trace = json.loads(mit_path.read_text())
    assert trace['commands'] == []
    assert len(trace['mit_commands']) >= 6 * len(events)
    assert all(kp == cfg.robot.mit.kp for _, _, kp, _ in trace['mit_commands'])
    # Confirm mit_all supplies non-zero gripper velocity feedforward during gripper motion.
    g_vels = [gv for _, _, _, gv in trace['mit_commands']]
    assert any(gv > 1.0 for gv in g_vels) and any(gv < -1.0 for gv in g_vels)
    # Confirm sub-steps include strictly intermediate targets during motion (not 30Hz stair-steps).
    qs = [q0 for q0, _, _, _ in trace['mit_commands']]
    deltas = [qs[i] - qs[i - 1] for i in range(1, len(qs)) if qs[i] > qs[i - 1] + 1e-6]
    assert deltas and min(deltas) < 0.005
    np.testing.assert_allclose(trace['q'][:6], 0, atol=1e-9)

    # 2. Verify pos_vel backward compatibility still uses send() only.
    cfg_pv = DeployConfig.load(overrides=['robot.simulated=true', 'robot.control_mode=pos_vel'])
    pv_path = tmp_path / 'pv_trace.json'
    monkeypatch.setenv('SIM_TRACE', str(pv_path))
    robot_pv = RobotProcess(cfg_pv, dry_run=True, backend_factory=TracedBackend)
    try:
        res, _, _ = robot_pv.reserve(0)
        assert robot_pv.submit(res, np.tile([.2]*6 + [.9], (50, 1)))
        until(lambda: robot_pv.snapshot()['cursor'] >= 4)
    finally:
        robot_pv.close()
    pv_trace = json.loads(pv_path.read_text())
    assert len(pv_trace['commands']) > 0 and pv_trace['mit_commands'] == []

def test_serial_preflight_and_read_only_feedback():
    cfg = DeployConfig.load().robot
    sdk = {'param_file': 'motor_param/6dof_Panthera_params_follower.yaml'}
    with patch('deploy.robots.panthera.preflight.sdk_serial_ports', return_value=['/fake']), \
            patch('deploy.robots.panthera.preflight.subprocess.run') as run:
        run.return_value = SimpleNamespace(returncode=0, stdout='123', stderr='')
        with pytest.raises(RuntimeError, match='busy'):
            preflight(cfg, sdk)
    backend = FollowerDriver(cfg, True, Mock())
    fake = backend.robot
    fake.motor_count = 6
    motors = [SimpleNamespace(time=1, position=0., fault=0) for _ in range(7)]
    fake.get_current_state.return_value = motors[:6]
    fake.get_current_state_gripper.return_value = motors[-1]
    backend.start()
    np.testing.assert_array_equal(backend.feedback(None), 0)
    backend.send_pos_vel(np.ones(7), np.ones(6), False)
    backend.stop()
    fake.Joint_Pos_Vel.assert_not_called()
    fake.gripper_control.assert_not_called()
    fake.set_stop.assert_not_called()
    backend.monitor.updated[2] -= .51
    assert backend.feedback(None) is None
    motors[1].fault = 1
    with pytest.raises(RuntimeError, match='fault'):
        backend.feedback(None)


def test_camera_age_skew_and_callback_isolation():
    base = DeployConfig.load().cameras
    cfg = replace(base, simulated=True,
                  streams={k: replace(s, warmup_frames=1, width=16, height=16) for k, s in base.streams.items()})
    gate = threading.Event()
    cameras = Cameras(cfg, on_frame=lambda *args: gate.wait(.5))
    try:
        until(lambda: cameras.latest[CAMERA_KEYS[0]][1]['sequence'] > 5)
        images, metadata = cameras.read_latest()
        assert all(not rgb.flags.writeable for rgb in images.values())
        with cameras.condition:
            m = cameras.latest[CAMERA_KEYS[0]][1]
            m['host_monotonic_ns'] -= 200_000_000
            with pytest.raises(TimeoutError, match='skew'):
                cameras.read_latest(1)
            with pytest.raises(TimeoutError, match='Stale'):
                cameras.read_latest(.01)
    finally:
        gate.set()
        cameras.close()


def test_recorder_encoder_queue_and_disk_failures(tmp_path):
    cfg = DeployConfig.load()
    c = replace(cfg.cameras, streams={k: replace(s, width=16, height=16) for k, s in cfg.cameras.streams.items()})
    rc = replace(cfg.recorder, recording_queue_size=1)
    r = Recorder(tmp_path / 'episode', rc, c, cfg.to_dict())
    key = CAMERA_KEYS[0]
    gate = threading.Event()
    arrived = threading.Event()
    def slow(rgb):
        arrived.set()
        gate.wait(1)
        raise BrokenPipeError()
    try:
        assert len(r.writers) == 2
        r.writers[key].write = slow
        r.on_frame(key, np.zeros((16, 16, 3), np.uint8), {})
        assert arrived.wait(2)
        r.event(event='queued')
        r.event(event='dropped')
        assert r.dropped_frames == 1
        r.writers[key].proc.kill()
        gate.set()
    finally:
        r.close()
    assert r.dropped_frames >= 2
    assert json.loads((r.directory / 'rollout.jsonl').read_text())['event'] == 'queued'
    r = Recorder(tmp_path / 'episode', rc, c, {})
    r.observation(0, {})
    r.close()
    assert r.dropped_frames


class FakeFrame:
    def __init__(self, number):
        self.number = number

    def get_frame_number(self):
        return self.number

    def get_timestamp(self):
        return self.number * 1000 / 30

    def get_frame_timestamp_domain(self):
        return 'hardware_clock'

    def get_data(self):
        return np.tile(np.array([self.number % 256, 17, 33], dtype=np.uint8), (6, 8, 1))


class FakeSensor:
    def __init__(self, name, *, active_streams=(), is_color=False, supported=None, ranges=None):
        self.name = name
        self._active_streams = active_streams
        self._is_color = is_color
        self._supported = set(supported) if supported is not None else {
            'enable_auto_exposure', 'exposure', 'gain',
            'enable_auto_white_balance', 'white_balance', 'power_line_frequency',
        }
        self._ranges = ranges or {}
        self.calls = []

    def get_active_streams(self):
        return [SimpleNamespace(stream_type=lambda s=s: s) for s in self._active_streams]

    def is_color_sensor(self):
        return self._is_color

    def supports(self, option):
        return option in self._supported

    def get_option_range(self, option):
        lo, hi = self._ranges.get(option, (0, 100000))
        return SimpleNamespace(min=lo, max=hi, step=1, default=lo)

    def set_option(self, option, value):
        lo, hi = self._ranges.get(option, (0, 100000))
        if not lo <= value <= hi:
            raise RuntimeError(f'out of range {value}')
        self.calls.append((option, value))


class FakeRealSense:
    stream = SimpleNamespace(color=1, depth=2)
    format = SimpleNamespace(rgb8=1)
    option = SimpleNamespace(
        enable_auto_exposure='enable_auto_exposure',
        exposure='exposure',
        gain='gain',
        enable_auto_white_balance='enable_auto_white_balance',
        white_balance='white_balance',
        power_line_frequency='power_line_frequency',
    )

    def __init__(self, fail_start=None, gap=False, sensors_by_serial=None):
        self.pipelines = []
        self.sensors = {}
        self.fail_start, self.gap = fail_start, gap
        self._sensors_by_serial = sensors_by_serial or {}

    def config(self):
        config = SimpleNamespace(serial=None, enable_stream=lambda *a: None)
        config.enable_device = lambda serial: setattr(config, 'serial', serial)
        return config

    def pipeline(self):
        sdk = self
        class Pipeline:
            def __init__(self):
                self.stopped = threading.Event()
                self.number = self.stop_calls = 0
                self.started = False

            def start(self, config):
                if config.serial == sdk.fail_start:
                    raise RuntimeError('injected camera start failure')
                self.started = True
                sensors = sdk._sensors_by_serial.get(config.serial)
                if sensors is None:
                    sensors = [FakeSensor('RGB Camera', active_streams=(sdk.stream.color,), is_color=True)]
                sdk.sensors[config.serial] = sensors
                return SimpleNamespace(get_device=lambda: SimpleNamespace(query_sensors=lambda: sensors))

            def wait_for_frames(self, timeout):
                if self.stopped.wait(0.005):
                    raise RuntimeError('pipeline stopped')
                self.number += 1
                if sdk.gap and self.number == 3:
                    self.number += 1
                frame = FakeFrame(self.number)
                return SimpleNamespace(get_color_frame=lambda: frame)

            def stop(self):
                self.stop_calls += 1
                self.stopped.set()
                if not self.started:
                    raise RuntimeError('pipeline never started')
        pipeline = Pipeline()
        self.pipelines.append(pipeline)
        return pipeline


def test_camera_manual_options_support_d435i_and_d405_and_cleanup_on_error():
    base = DeployConfig.load().cameras
    cfg = replace(
        base,
        streams={
            'cam_high': replace(base.streams['cam_high'], warmup_frames=2,
                                exposure=160, gain=48, white_balance=6500, power_line_frequency=1),
            'cam_left_wrist': replace(base.streams['cam_left_wrist'], warmup_frames=2,
                                      exposure=20000, gain=18, white_balance=5400, power_line_frequency=1),
        },
    )
    head_serial = cfg.streams['cam_high'].serial
    wrist_serial = cfg.streams['cam_left_wrist'].serial
    head_depth = FakeSensor('Stereo Module', active_streams=(), is_color=False)
    head_rgb = FakeSensor('RGB Camera', active_streams=(FakeRealSense.stream.color,), is_color=True,
                          ranges={'exposure': (1, 10000), 'gain': (0, 128), 'white_balance': (2800, 6500)})
    wrist_stereo = FakeSensor('Stereo Module', active_streams=(FakeRealSense.stream.color,), is_color=False,
                              ranges={'exposure': (1, 165000), 'gain': (16, 248), 'white_balance': (2800, 6500)})
    rs = FakeRealSense(sensors_by_serial={
        head_serial: [head_depth, head_rgb],
        wrist_serial: [wrist_stereo],
    })
    with patch.dict(sys.modules, pyrealsense2=rs):
        cameras = Cameras(cfg)
        cameras.close()
    assert head_depth.calls == []
    assert head_rgb.calls == [
        ('power_line_frequency', 1),
        ('enable_auto_exposure', 0), ('exposure', 160), ('gain', 48),
        ('enable_auto_white_balance', 0), ('white_balance', 6500),
    ]
    assert wrist_stereo.calls == [
        ('power_line_frequency', 1),
        ('enable_auto_exposure', 0), ('exposure', 20000), ('gain', 18),
        ('enable_auto_white_balance', 0), ('white_balance', 5400),
    ]

    # Out-of-range option raises actionable ValueError and cleans up already-started pipelines.
    bad_cfg = replace(cfg, streams={**cfg.streams, 'cam_left_wrist': replace(cfg.streams['cam_left_wrist'], gain=5)})
    rs_bad = FakeRealSense(sensors_by_serial={
        head_serial: [FakeSensor('RGB Camera', active_streams=(FakeRealSense.stream.color,), is_color=True)],
        wrist_serial: [FakeSensor('Stereo Module', active_streams=(FakeRealSense.stream.color,),
                                  ranges={'gain': (16, 248)})],
    })
    with patch.dict(sys.modules, pyrealsense2=rs_bad), pytest.raises(ValueError, match=r'min=16, max=248'):
        Cameras(bad_cfg)
    assert all(p.stop_calls == 1 for p in rs_bad.pipelines)


def test_hardware_frame_numbers_and_partial_camera_start():
    base = DeployConfig.load().cameras
    config = replace(base, streams={k: replace(s, warmup_frames=3) for k, s in base.streams.items()})
    rs = FakeRealSense(gap=True)
    gaps = []
    with patch.dict(sys.modules, pyrealsense2=rs):
        cameras = Cameras(config, on_frame=lambda key, rgb, meta: gaps.append(meta['missing_before']))
        try:
            until(lambda: 1 in gaps)
        finally:
            cameras.close()
    assert all(p.stop_calls == 1 for p in rs.pipelines)
    rs = FakeRealSense(fail_start=config.streams['cam_left_wrist'].serial)
    with patch.dict(sys.modules, pyrealsense2=rs), pytest.raises(RuntimeError, match='start failure'):
        Cameras(config)
    assert rs.pipelines[0].stop_calls == 1


@pytest.mark.parametrize('exit_home,interrupted', [(False, False), (False, True), (True, False), (True, True)])
def test_normal_or_interrupted_episode_stops_once(tmp_path, monkeypatch, exit_home, interrupted):
    from deploy.core.runner import run

    cfg = DeployConfig.load(overrides=[f'robot.homing.on_exit={int(exit_home)}', 'robot.control_mode=pos_vel'])
    path = tmp_path / 'commands.json'
    monkeypatch.setenv('SIM_TRACE', str(path))
    robot = RobotProcess(cfg, dry_run=True, backend_factory=TracedBackend)
    def episode(*args):
        reservation, _, _ = robot.reserve(0)
        assert robot.submit(reservation, np.full((50, 7), .2))
        until(lambda: robot.snapshot()['cursor'] >= 6)
        if interrupted:
            raise KeyboardInterrupt

    try:
        with patch('deploy.core.runner.run_episode', side_effect=episode), patch('deploy.core.runner.RobotProcess', return_value=robot), \
                patch('deploy.core.runner.PolicyClient') as client, patch('deploy.core.runner.CameraHub'), \
                patch('deploy.core.runner.Recorder'), patch.object(robot, 'home', wraps=robot.home) as home:
            client.return_value.action_horizon = 50
            run('dry-run', cfg, interactive=False)
            home.assert_not_called()  # The one close transition owns single-episode shutdown.
    finally:
        robot.close()
    trace = json.loads(path.read_text())
    transitions = np.array([row[:2] for row in trace['commands'] if row[2]])
    assert len(transitions) >= 2
    q, v = transitions.T
    assert abs(v[-1]) < 1e-9
    assert max(abs(np.diff(v))) <= cfg.robot.motion.command_acceleration/cfg.robot.control_hz + 1e-9
    if exit_home:
        assert abs(q[-1]) < 1e-9
    else:
        assert q[-1] >= q[0] > 0 and np.all(np.diff(v) <= 1e-9)


@pytest.mark.parametrize('source', ['motor', 'camera'])
def test_run_preserves_original_fault_and_skips_home(tmp_path, monkeypatch, source):
    from deploy.core.runner import run

    cfg = DeployConfig.load(overrides=['robot.control_mode=pos_vel'])
    path = tmp_path / 'commands.json'
    monkeypatch.setenv('SIM_TRACE', str(path))
    robot = RobotProcess(cfg, dry_run=True, backend_factory=TracedBackend)
    observed = []
    def episode(config, robot, cameras, *_):
        res, _, _ = robot.reserve(0)
        assert robot.submit(res, np.full((50, 7), .2))
        until(lambda: robot.snapshot()['cursor'] >= 6)
        try:
            if source == 'motor':
                path.with_suffix('.fault').touch()
                until(lambda: not robot.process.is_alive())
                robot.snapshot()
            else:
                cameras.health()
        except RuntimeError as exc:
            observed.append(exc)
            raise

    try:
        with patch('deploy.core.runner.run_episode', side_effect=episode), patch('deploy.core.runner.RobotProcess', return_value=robot), \
                patch('deploy.core.runner.PolicyClient') as client, patch('deploy.core.runner.CameraHub') as cameras, \
                patch('deploy.core.runner.Recorder') as recorder, patch.object(robot, 'home', wraps=robot.home) as home:
            client.return_value.action_horizon = 50
            cameras.return_value.health.side_effect = RuntimeError('lost camera')
            cameras.return_value.close.side_effect = OSError('camera cleanup failed')
            recorder.return_value.close.side_effect = OSError('recorder cleanup failed')
            # Exercise a shared-memory name already unlinked by another owner.
            robot.memory.unlink()
            with pytest.raises(RuntimeError) as caught:
                run('dry-run', cfg, interactive=True)
            assert observed and caught.value is observed[0]
            home.assert_not_called()
            assert robot.closed and not robot.process.is_alive()
    finally:
        robot.close()
    trace = json.loads(path.read_text())
    assert trace['q'][0] > .001
    transitions = [row for row in trace['commands'] if row[2]]
    if source == 'motor':
        assert not transitions
    else:
        assert transitions and transitions[-1][1] == 0


class GripperTracedBackend(SimulatedBackend):
    def __init__(self, config, dry_run, sdk):
        super().__init__(config, dry_run, sdk)
        self.initial = np.array([.1, .2, 0., 0., 0., 0., config.gripper.closed])
        self.path = Path(os.environ['SIM_TRACE'])
        self.commands = []

    def send_pos_vel(self, target, velocity, homing):
        self.commands.append((target.tolist(), velocity.tolist(), bool(homing)))

    def stop(self):
        self.path.write_text(json.dumps(self.commands))


def test_open_gripper_uses_non_homing_send_and_keeps_joints_fixed(tmp_path, monkeypatch):
    cfg = DeployConfig.load(overrides=['robot.simulated=true', 'robot.control_mode=pos_vel'])
    path = tmp_path / 'gripper.json'
    monkeypatch.setenv('SIM_TRACE', str(path))
    robot = RobotProcess(cfg, dry_run=False, backend_factory=GripperTracedBackend)
    try:
        robot.open_gripper()
        snap = robot.snapshot()
        assert snap['measured'][6] == pytest.approx(cfg.robot.gripper.open)
        assert snap['last_target'][6] == pytest.approx(cfg.robot.gripper.open)
        np.testing.assert_allclose(snap['last_target'][:6], [.1, .2, 0., 0., 0., 0.], atol=1e-9)
        robot.home()
        home_snap = robot.snapshot()
        np.testing.assert_allclose(home_snap['last_target'][:6], np.zeros(6), atol=1e-9)
        assert home_snap['last_target'][6] == pytest.approx(cfg.robot.gripper.open)
    finally:
        robot.close(return_to_zero=False)
    commands = json.loads(path.read_text())
    non_homing = [c for c in commands if not c[2]]
    homing = [c for c in commands if c[2]]
    assert non_homing and homing
    grip = [c[0][6] for c in non_homing]
    assert grip[0] < grip[-1] == pytest.approx(cfg.robot.gripper.open)
    max_step = cfg.robot.gripper.max_step * abs(cfg.robot.gripper.open - cfg.robot.gripper.closed)
    assert max(abs(b - a) for a, b in zip(grip, grip[1:])) <= max_step + 1e-9
    for target, vel, _ in non_homing:
        np.testing.assert_allclose(target[:6], [.1, .2, 0., 0., 0., 0.], atol=1e-9)
        np.testing.assert_allclose(vel, np.zeros(6), atol=1e-9)
    assert all(c[0][6] == pytest.approx(cfg.robot.gripper.open) for c in homing)
