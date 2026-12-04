import io
"""Offline dual-arm acceptance: no SDK constructor, device or policy checkpoint is used."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import time
from unittest.mock import Mock, patch

import numpy as np
import pytest
import yaml

from deploy.panthera.config import DeployConfig
from deploy.panthera.dual_control import DualControl
from deploy.panthera.leader import JointLimits, SimulatedLeaderBackend
from deploy.panthera.robot import Health, RobotProcess, SimulatedBackend, preflight_dual
from deploy.panthera.runner import run
from deploy.panthera.trajectory import JointTrackingError
from deploy.panthera.trigger import ScriptedTrigger, EvdevTrigger
from deploy.tests.test_session import Loopback
from deploy.tools.replay_action_smoothing import replay


def config(*overrides):
    return DeployConfig.load(overrides=['dagger.enabled=true', 'dagger.wait_for_leader_motion=false',
        'robot.simulated=true', 'dagger.leader_simulated=true', 'cameras.simulated=true',
        'dagger.trigger_backend=none', 'cameras.camera_warmup_frames=1',
        'cameras.camera_width=32', 'cameras.camera_height=24',
        *overrides])


def sdks(cfg):
    return [yaml.safe_load(Path(path).read_text())['robot'] for path in
            (cfg.robot.robot_config, cfg.dagger.leader_config)]


def control(cfg):
    return DualControl(cfg, JointLimits.intersection(*sdks(cfg)))


@pytest.mark.parametrize('bad', ['dagger.servo_hz=175', 'dagger.leader_motor_timeout_ms=0',
    'dagger.leader_motor_timeout_ms=501', 'dagger.gravity_torque_limit=[30,1,1,1,1,1]',
    'dagger.teleop_acceleration=3', 'dagger.teleop_velocity=2', 'dagger.leader_rest_pose=[4,0,0,0,0,0]',
    'dagger.trigger_backend=evdev', 'dagger.leader_config=${SDK_ROOT}/panthera_python/robot_param/Follower.yaml',
    'dagger.armed_joint_threshold_rad=0', 'dagger.armed_gripper_threshold_rad=0',
    'dagger.armed_motion_time_s=-0.1', 'dagger.armed_kp_scale=1.5',
    'dagger.armed_kp_scale=-0.1', 'dagger.armed_joint_threshold_rad=0.6',
    'dagger.align_kp_scale=0', 'dagger.align_kp_scale=4'])
def test_invalid_config(bad):
    with pytest.raises(ValueError):
        config(bad)


def test_dual_limits_and_preflight():
    cfg = config()
    follower, leader = sdks(cfg)
    leader['joint_limits']['lower'][0] = 4
    with pytest.raises(ValueError, match='intersection'):
        JointLimits.intersection(follower, leader)
    cfg.robot.simulated = False
    cfg.dagger.leader_simulated = False
    with patch('deploy.panthera.robot.sdk_serial_ports', return_value=['/fake/a', '/fake/b']), \
            patch('deploy.panthera.robot.check_owners') as check_owners:
        preflight_dual(cfg, follower, leader)
    check_owners.assert_called_once_with(['/fake/a', '/fake/b'])
    with patch('deploy.panthera.robot.sdk_serial_ports', return_value=['/fake/a', '/fake/a']), \
            pytest.raises(RuntimeError, match='same physical port'):
        preflight_dual(cfg, follower, leader)


def test_manual_projection_and_recovery():
    cfg = config('dagger.divergence_time_s=.1')
    ctrl = control(cfg)
    period = ctrl.buffer.period_ns
    now = time.monotonic_ns()
    measured = np.zeros(7)
    ctrl.begin('teleop', now)
    row = ctrl.follower_tick(now, measured, measured, False)
    assert row['action_source'] == 'aligning' and row['action_sdk'] is None
    ctrl.follower_tick(now+period, measured, measured, False)
    assert ctrl.mode == 'HUMAN'
    hand = np.array([4., -8., -9., 7., -4., 10., 5.])
    for i in range(2, 10):
        row = ctrl.follower_tick(now+i*period, ctrl.q.copy(), hand, False)
        if ctrl.mode == 'HOLD':
            break
        assert row['action_sdk'] == row['leader_measured_sdk'] == hand.tolist()
        assert row['applied_sdk'] != row['action_sdk']
        assert np.max(abs(ctrl.v)) <= cfg.dagger.teleop_velocity
        assert np.all(ctrl.q >= ctrl.limits.lower) and np.all(ctrl.q <= ctrl.limits.upper)
    assert ctrl.reason == 'divergence' and row['action_sdk'] is None
    ctrl.request('takeover', now+10*period)
    for i in range(10, 30):
        ctrl.follower_tick(now+i*period, ctrl.q.copy(), ctrl.q.copy(), False)
    assert ctrl.mode == 'HUMAN'
    with pytest.raises(JointTrackingError, match='Human joint tracking'):
        ctrl.follower_tick(now+30*period, ctrl.q+1, ctrl.q, False)


def test_grab_alignment_timeout_and_stale_block():
    cfg = config('dagger.auto_takeover=true', 'dagger.grab_time_s=.05', 'dagger.align_timeout_s=.15')
    ctrl = control(cfg)
    now = time.monotonic_ns()
    ctrl.begin('dagger', now)
    stale = ctrl.buffer.reserve(now, 0)
    ctrl.leader_target = np.zeros(7)
    modes = []
    for i in range(12):
        row = ctrl.follower_tick(now+i*ctrl.buffer.period_ns, np.zeros(7), np.ones(7), False)
        modes.append(ctrl.mode)
        assert row['action_sdk'] is None
    assert 'ALIGNING' in modes and ctrl.reason == 'align_timeout'
    ctrl.request('takeover', now)
    ctrl.request('handback', now)
    assert ctrl.can_infer()
    assert not ctrl.install(stale, np.ones((50, 7)), None, now)


def test_golden_wire_episode(tmp_path):
    cfg = config(f'recorder.log_root={tmp_path}', 'session.max_steps=65', 'trajectory.execute_steps=3',
                 'trajectory.rtc_delay_steps=3', 'robot.return_to_zero_on_exit=true')
    trigger = ScriptedTrigger([(8, 'takeover'), (45, 'handback'), (63, 'end_success')])
    server = Loopback(cfg, on_predict=lambda rtc: time.sleep(.007))
    try:
        run('dagger', cfg, interactive=False, trigger=trigger)
    finally:
        server.close()
    directory, = tmp_path.iterdir()
    rows = [json.loads(l) for l in (directory/'rollout.jsonl').read_text().splitlines()]
    commands = [r for r in rows if r['event'] == 'command']
    human = [r for r in commands if r['action_source'] == 'human']
    assert human and any(r['action_source'] == 'aligning' for r in commands)
    policy = [r for r in commands if r['action_source'] == 'policy']
    assert policy[0]['step'] < human[0]['step'] < human[-1]['step'] < policy[-1]['step']
    assert all(r['action_sdk'] == r['policy_requested_sdk'] for r in policy)
    assert any(r['action_sdk'] != r['applied_sdk'] for r in policy)
    assert all(r['action_sdk'] == r['leader_measured_sdk'] and r['is_intervention'] for r in human)
    for row in commands:
        if row['action_source'] == 'aligning':
            assert not any(row['velocity_sdk'])
        if row['action_source'] not in ('human', 'policy'):
            assert row['action_sdk'] is None
    speeds = np.array([r['velocity_sdk'] for r in commands])
    assert abs(np.diff(speeds, axis=0)).max() <= cfg.dagger.teleop_acceleration/30 + 1e-8
    assert abs(speeds).max() <= cfg.dagger.teleop_velocity
    requests = [r for r in rows if r['event'] == 'inference_request']
    # Requests use the original seed + chunk, so inspect the first post-handback request on the wire.
    next_policy = next(r for r in policy if r['step'] > human[-1]['step'])
    preds = [r for r in rows if r['event'] == 'prediction' and r['accepted']]
    pred = preds[next_policy['policy_plan_version']-1]
    req = next(r for r in requests if r['chunk'] == pred['chunk'])
    assert req['prefix_len'] == 0
    assert next(rtc for _, rtc, seed in server.requests if seed == req['seed']) is None
    metrics, _, _ = replay(directory, 1.5, 'acceleration')
    assert metrics['checked_requested'] == len(policy)
    policy[-1]['policy_requested_sdk'][0] += .125
    (directory/'rollout.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    with pytest.raises(AssertionError):
        replay(directory, 1.5, 'acceleration')


def test_teleop_scoring_discard_and_quit(tmp_path):
    cfg = config(f'recorder.log_root={tmp_path}', 'session.max_steps=6')
    with patch('builtins.input', side_effect=['s 4', '', 'd', '', 'f', 'q']), \
            patch('deploy.panthera.policy_client.PolicyClient', side_effect=AssertionError):
        run('teleop', cfg, trigger=ScriptedTrigger([]), interactive=True)
    records = [json.loads(p.read_text()) for p in sorted(tmp_path.glob('*/episode_meta.json'))]
    assert len(list(tmp_path.iterdir())) == len(records) == 2
    assert [(r['success'], r['score']) for r in records] == [(True, 4), (False, None)]
    for r in records:
        assert r['total_steps'] == 6 and 0 < r['human_steps'] < 6
        assert r['intervention_ratio'] == r['human_steps']/6
        assert r['segments'][0]['start_step'] == 0 and r['segments'][-1]['end_step'] == 5


class FaultLeader(SimulatedLeaderBackend):
    def feedback(self):
        if Path(os.environ['DUAL_TRACE'], 'leader.fault').exists():
            raise TimeoutError('leader watchdog expired')
        return super().feedback()

    def stop(self):
        Path(os.environ['DUAL_TRACE'], 'leader.stop').write_text(str(os.getpid()))


class FaultFollower(SimulatedBackend):
    def feedback(self, target):
        if Path(os.environ['DUAL_TRACE'], 'follower.fault').exists():
            raise OSError('follower refused command')
        return super().feedback(target)

    def stop(self):
        Path(os.environ['DUAL_TRACE'], 'follower.stop').write_text(str(os.getpid()))


@pytest.mark.parametrize('arm,error', [('leader', TimeoutError), ('follower', OSError)])
def test_both_stop_on_original_fault(tmp_path, monkeypatch, arm, error):
    monkeypatch.setenv('DUAL_TRACE', str(tmp_path))
    robot = RobotProcess(config(), backend_factory=FaultFollower, leader_factory=FaultLeader)
    try:
        (tmp_path/f'{arm}.fault').touch()
        robot.process.join(3)
        with pytest.raises(error, match=arm):
            robot.snapshot()
    finally:
        with pytest.raises(error, match=arm):
            robot.close()
    assert (tmp_path/'leader.stop').read_text() == (tmp_path/'follower.stop').read_text() == str(robot.process.pid)


def test_evdev_hold_grab_release():
    cfg = config().dagger
    cfg.trigger_mode = 'hold'
    trigger = EvdevTrigger(cfg)
    module = Mock()
    module.ecodes.ecodes = {'KEY_SPACE': 57}
    with patch.dict('sys.modules', evdev=module):
        trigger.start()
        device = module.InputDevice.return_value
        device.grab.assert_called_once()
        device.read.side_effect = [[Mock(type=1, code=57, value=v) for v in (1, 2, 0)], BlockingIOError()]
        assert trigger.poll(0, 'POLICY') == 'takeover'
        assert trigger.poll(1, 'HUMAN') == 'handback'
        with trigger.paused():
            device.close.assert_called_once()
        trigger.close()


def test_leader_watchdog_compensation_and_readonly():
    from types import SimpleNamespace
    from deploy.panthera.leader import LeaderDriver
    cfg = config()
    device = Mock(motor_count=6)
    driver = LeaderDriver(cfg, False, device)
    driver.start()
    device.set_timeout.assert_called_once_with(150)
    states = [SimpleNamespace(fault=0, time=10, position=.1, velocity=.5) for _ in range(7)]
    device.get_current_state.return_value = states[:6]
    device.get_current_state_gripper.return_value = states[-1]
    q, v = driver.feedback()
    device.get_Gravity.return_value = np.full(6, 40.)
    device.get_friction_compensation.return_value = np.ones(6)
    driver.send_gravity_comp(v)
    pos, vel, torque, kp, kd = device.pos_vel_tqe_kp_kd.call_args.args
    np.testing.assert_array_equal(torque, cfg.dagger.gravity_torque_limit)
    assert not np.any([kp, kd])
    device.gripper_control_MIT.assert_called_once_with(1.5, 0, 0., 0., .02, send=False)
    device.gripper_control_MIT.reset_mock()
    driver.hold_here()
    device.gripper_control_MIT.assert_called_once_with(.1, 0, 0., .2, .02, send=False)
    driver.monitor.updated[3] -= 1
    assert driver.feedback() is None
    device.gripper_control_MIT.return_value = False
    with pytest.raises(RuntimeError, match='rejected'):
        driver.hold_here()
    device.reset_mock()
    cfg.dagger.leader_active_in_dry_run = False
    passive = LeaderDriver(cfg, True, device)
    passive.start()
    passive.feedback()
    passive.send_gravity_comp(v)
    passive.hold_here()
    device.pos_vel_tqe_kp_kd.assert_not_called()


def test_nonzero_leader_parked_until_stop():
    cfg = config('dagger.leader_rest_pose=[.12,0,0,0,0,0]')
    robot = RobotProcess(cfg)
    try:
        robot.begin_episode('teleop')
        robot.home()
        time.sleep(.15)
        assert abs(robot.snapshot()['leader_measured'][0] - .12) < .005
        np.testing.assert_allclose(robot.snapshot()['measured'][:6], 0)
    finally:
        robot.close(return_to_zero=False)


def test_hardware_independent_keyboard_pause_and_disablement():
    import pty
    import termios
    from deploy.panthera.trigger import KeyboardTrigger
    cfg = config().dagger
    master, slave = pty.openpty()
    try:
        with os.fdopen(slave, 'r') as tty_stream:
            saved = termios.tcgetattr(tty_stream)
            trigger = KeyboardTrigger(cfg, tty_stream)
            trigger.start()
            os.write(master, b' ')
            assert trigger.poll(0, 'POLICY') == 'takeover'
            os.write(master, b' ')
            assert trigger.poll(1, 'ARMED') == 'handback'
            os.write(master, b's')
            assert trigger.poll(2, 'HUMAN') == 'end_success'
            with trigger.paused():
                assert termios.tcgetattr(tty_stream) == saved
            trigger.close()
        with open(os.devnull) as stream:
            disabled = KeyboardTrigger(cfg, stream)
            disabled.start()
            assert disabled.poll(0, 'POLICY') is None
    finally:
        os.close(master)


def test_human_grasp_keeps_tracking_with_blocked_gripper():
    ctrl = control(config())
    measured = np.r_[np.zeros(6), .9]
    hand = measured.copy()
    ctrl.begin('teleop', 0)
    ctrl.follower_tick(0, measured, hand, False)
    ctrl.follower_tick(ctrl.buffer.period_ns, measured, hand, False)
    hand[6] = .2
    for i in range(2, 32):
        row = ctrl.follower_tick(i * ctrl.buffer.period_ns, measured, hand, False)
        assert row['action_source'] == 'human'
        assert row['action_sdk'][6] == .2 and row['follower_measured_sdk'][6] == .9
    assert ctrl.q[6] == pytest.approx(.2)


def test_alignment_ignores_gripper_and_limits_first_human_step():
    cfg = config()
    ctrl = control(cfg)
    measured = np.r_[np.zeros(6), .4]
    hand = np.r_[np.zeros(6), .7]
    ctrl.begin('teleop', 0)
    ctrl.follower_tick(0, measured, hand, False)
    row = ctrl.follower_tick(ctrl.buffer.period_ns, measured, hand, False)
    assert row['action_source'] == 'human' and row['action_sdk'][6] == .7
    assert 0 < row['applied_sdk'][6] - measured[6] <= cfg.robot.max_gripper_step + 1e-12


def test_invalid_policy_install_enters_hold():
    cfg = config()
    ctrl = control(cfg)
    zero = np.zeros(7)
    now = time.monotonic_ns()
    ctrl.begin('dagger', now)
    ctrl.follower_tick(now, zero, zero, False)
    res = ctrl.buffer.reserve(now, 0)
    actions = np.full((cfg.trajectory.horizon, 7), 99.)
    assert not ctrl.install(res, actions, None, now)
    assert (ctrl.mode, ctrl.reason) == ('HOLD', 'policy_target')


class ContactFollower(FaultFollower):
    def feedback(self, target):
        measured = super().feedback(target)
        if Path(os.environ['DUAL_TRACE'], 'contact').exists():
            measured[0] -= .6
            self.blocked = True
        return measured

    def send(self, target, velocity, homing):
        if getattr(self, 'blocked', False):
            Path(os.environ['DUAL_TRACE'], 'command_after_contact').touch()


@pytest.mark.parametrize('mode,error', [('dagger', 'Robot is not following the previous command'),
                                        ('teleop', 'Human joint tracking error')])
def test_run_joint_collision_fault_stops_both_arms(tmp_path, monkeypatch, mode, error):
    monkeypatch.setenv('DUAL_TRACE', str(tmp_path))
    cfg = config(f'recorder.log_root={tmp_path}/episodes', 'session.max_steps=45')
    robot = RobotProcess(cfg, backend_factory=ContactFollower, leader_factory=FaultLeader)
    original_snapshot = robot.snapshot
    faults = []

    def snapshot():
        try:
            return original_snapshot()
        except JointTrackingError as exc:
            with robot.lock:
                faults.append((robot.state['health'].item(), exc))
            raise

    class ContactTrigger(ScriptedTrigger):
        def poll(self, step, control_mode):
            if (control_mode == 'HUMAN' or control_mode == 'POLICY' and robot.snapshot()['cursor'] > 0):
                (tmp_path/'contact').touch()

    with ExitStack() as stack:
        stack.callback(robot.close)
        if mode == 'dagger':
            server = Loopback(cfg, on_predict=lambda rtc: None)
            stack.callback(server.close)
        stack.enter_context(patch('deploy.panthera.robot.RobotProcess', return_value=robot))
        stack.enter_context(patch.object(robot, 'snapshot', side_effect=snapshot))
        with pytest.raises(JointTrackingError, match=error) as caught:
            run(mode, cfg, interactive=False, trigger=ContactTrigger([]))
    assert faults and faults[0] == (Health.FAULT, caught.value)
    assert not (tmp_path/'command_after_contact').exists()
    for arm in ('leader', 'follower'):
        assert (tmp_path/f'{arm}.stop').read_text() == str(robot.process.pid)


class ParkingFollower(SimulatedBackend):
    def __init__(self, config, dry_run, sdk):
        super().__init__(config, dry_run, sdk)
        self.initial[0] = .3
        self.commands = []

    def send(self, target, velocity, homing):
        self.commands.append(target.tolist())

    def stop(self):
        Path(os.environ['DUAL_TRACE'], 'follower.stop').write_text(json.dumps(self.commands))


class ParkingLeader(SimulatedLeaderBackend):
    def __init__(self, config, dry_run):
        super().__init__(config, dry_run)
        self.q[0] = .3
        self.arrived = None

    def feedback(self):
        q, v = super().feedback()
        if np.max(abs(q[:6] - self.d.leader_rest_pose)) < .01:
            if self.arrived is None:
                self.arrived = time.monotonic()
        else:
            self.arrived = None
        return q, v

    def stop(self):
        settled = time.monotonic() - self.arrived if self.arrived is not None else 0
        Path(os.environ['DUAL_TRACE'], 'leader.stop').write_text(json.dumps([self.q.tolist(), settled]))


@pytest.mark.parametrize('interrupted', [False, True])
def test_close_parks_leader_and_holds_nonzero_follower(tmp_path, monkeypatch, interrupted):
    cfg = config('robot.return_to_zero_on_exit=false', 'dagger.leader_rest_pose=[.12,0,0,0,0,0]')
    monkeypatch.setenv('DUAL_TRACE', str(tmp_path))
    robot = RobotProcess(cfg, backend_factory=ParkingFollower, leader_factory=ParkingLeader)
    if interrupted:
        with pytest.raises(KeyboardInterrupt):
            try:
                raise KeyboardInterrupt
            finally:
                robot.close()
    else:
        robot.close(return_to_zero=False)  # Normal end of run() uses this explicit flag.
    pose, settled = json.loads((tmp_path/'leader.stop').read_text())
    np.testing.assert_allclose(pose[:6], cfg.dagger.leader_rest_pose, atol=.01)
    assert settled >= .2
    commands = json.loads((tmp_path/'follower.stop').read_text())
    assert len(commands) >= 6
    np.testing.assert_allclose(np.asarray(commands)[:, 0], .3)
    np.testing.assert_allclose(np.asarray(commands)[:, 1:], 0.)


class UnpicklableLeader(FaultLeader):
    def feedback(self):
        if Path(os.environ['DUAL_TRACE'], 'leader.fault').exists():
            exc = OSError('simulated leader disconnect')
            exc.callback = lambda: None
            raise exc
        return super().feedback()


def test_unpicklable_fault_reports_original_reason_and_stops(tmp_path, monkeypatch):
    cfg = config()
    monkeypatch.setenv('DUAL_TRACE', str(tmp_path))
    robot = RobotProcess(cfg, backend_factory=FaultFollower, leader_factory=UnpicklableLeader)
    try:
        (tmp_path/'leader.fault').touch()
        robot.process.join(3)
        assert not robot.process.is_alive()
        with robot.lock:
            assert robot.state['health'] == Health.FAULT
            assert robot.state['reason'].item() == b'OSError: simulated leader disconnect'
        with pytest.raises(RuntimeError) as caught:
            robot.snapshot()
        assert str(caught.value) == repr(OSError('simulated leader disconnect'))
    finally:
        with pytest.raises(RuntimeError, match='simulated leader disconnect'):
            robot.close()
    for arm in ('leader', 'follower'):
        assert (tmp_path/f'{arm}.stop').read_text() == str(robot.process.pid)


def test_dual_submit_updates_shared_state_immediately():
    cfg = config('session.max_steps=100')
    robot = RobotProcess(cfg)
    try:
        robot.begin_episode('dagger')
        res, _, _ = robot.reserve(0)
        assert robot.submit(res, np.zeros((cfg.trajectory.horizon, 7)), None)
        snap = robot.snapshot()
        assert snap['remaining'] == cfg.trajectory.horizon and not snap['resync']
        res2, _, _ = robot.reserve(0)
        assert robot.snapshot()['remaining'] == 0
        assert not robot.submit(res2, np.full((cfg.trajectory.horizon, 7), 99.), None)
        snap = robot.snapshot()
        assert snap['control_mode'] == 'HOLD' and snap['hold_reason'] == 'policy_target'
    finally:
        robot.close(return_to_zero=False)


def test_dagger_policy_executes_continuously_without_wiping_buffer(tmp_path):
    cfg = config(f'recorder.log_root={tmp_path}', 'session.max_steps=60', 'trajectory.execute_steps=15',
                 'trajectory.rtc_delay_steps=8', 'robot.return_to_zero_on_exit=false')
    server = Loopback(cfg, on_predict=lambda rtc: time.sleep(.15))
    try:
        run('dagger', cfg, interactive=False, trigger=ScriptedTrigger([]))
    finally:
        server.close()
    directory, = tmp_path.iterdir()
    rows = [json.loads(l) for l in (directory/'rollout.jsonl').read_text().splitlines()]
    commands = [r for r in rows if r['event'] == 'command']
    policy = [r for r in commands if r['action_source'] == 'policy']
    preds = [r for r in rows if r['event'] == 'prediction' and r['accepted']]
    assert len(commands) == 60
    assert len(policy) >= 48
    assert any(p['prefix_len'] == 8 for p in preds)
    assert 2 <= len(preds) <= 5


def test_dagger_prints_keyboard_shortcuts_and_mode_transitions(tmp_path, capsys):
    cfg = config(f'recorder.log_root={tmp_path}', 'session.max_steps=30', 'trajectory.execute_steps=5',
                 'trajectory.rtc_delay_steps=3', 'dagger.trigger_backend=keyboard',
                 'robot.return_to_zero_on_exit=false')
    trigger = ScriptedTrigger([(8, 'takeover'), (22, 'end_success')])
    server = Loopback(cfg, on_predict=lambda rtc: time.sleep(.005))
    try:
        run('dagger', cfg, interactive=False, trigger=trigger)
    finally:
        server.close()
    out = capsys.readouterr().out
    for token in ('Space', 'end_success', 'end_fail', 'discard', 'Ctrl+C',
                  'Mode: POLICY', 'POLICY -> ALIGNING', 'ALIGNING -> HUMAN', 'Triggered: end_success'):
        assert token in out or (token == 'discard' and '丢弃本回合' in out)


def test_mit_teleop_drivers_align_with_sdk_5_teleop_control():
    from types import SimpleNamespace
    from deploy.panthera.leader import LeaderDriver
    from deploy.panthera.robot import FollowerDriver

    cfg = config('dagger.follower_teleop_mode=mit')
    d = cfg.dagger

    # FollowerDriver MIT path
    f_dev = Mock(motor_count=6)
    f_states = [SimpleNamespace(fault=0, time=10, position=.1, velocity=.4, torque=.8) for _ in range(7)]
    f_dev.get_current_state.return_value = f_states[:6]
    f_dev.get_current_state_gripper.return_value = f_states[-1]
    f_dev.get_Gravity.return_value = np.full(6, 1.5)
    f_dev.get_friction_compensation.return_value = np.full(6, .2)
    f_dev.gripper_control_MIT.return_value = True
    f_dev.pos_vel_tqe_kp_kd.return_value = True
    follower = FollowerDriver(cfg.robot, False, f_dev)
    q = follower.feedback(None)
    assert q.shape == (7,) and follower.tau[6] == pytest.approx(.8)
    # Error within torque cap (0.5 / 4.0 = 0.125 rad): passes target & velocity directly
    target_near = np.array([.2, .3, .4, -.1, .05, -.05, .15])
    vel7 = np.array([.5, -.5, .2, 1.2, -.3, 1.5, -.4])
    follower.send_mit(target_near, vel7, d)
    f_dev.gripper_control_MIT.assert_called_once_with(.15, -.4, 0., 4., .4, send=False)
    # Large error (1.1 - 0.1 = 1.0 rad): clamps target to 0.1 + 0.125 = 0.225 (0.5 Nm)
    # and matches measured velocity (0.4) when moving toward target so kd does not brake free motion.
    f_dev.gripper_control_MIT.reset_mock()
    target7 = np.array([.2, .3, .4, -.1, .05, -.05, 1.1])
    follower.send_mit(target7, vel7, d)
    g_pos, g_vel, g_tau, g_kp, g_kd = f_dev.gripper_control_MIT.call_args.args
    assert g_pos == pytest.approx(.225) and g_vel == pytest.approx(.4) and (g_tau, g_kp, g_kd) == (0., 4., .4)
    # When stalled on an object (v=0) or reversing (v<0 while opening), velocity feedforward is zeroed.
    for v_meas in (0., -.4):
        f_dev.gripper_control_MIT.reset_mock()
        follower.v[6] = v_meas
        follower.send_mit(target7, vel7, d)
        g_pos, g_vel, g_tau, g_kp, g_kd = f_dev.gripper_control_MIT.call_args.args
        assert g_pos == pytest.approx(.225) and (g_vel, g_tau, g_kp, g_kd) == (0., 0., 4., .4)
    assert f_dev.gripper_control_MIT.call_args.kwargs == {'send': False}
    pos, vel, tau, kp, kd = f_dev.pos_vel_tqe_kp_kd.call_args.args
    np.testing.assert_allclose(pos, target7[:6])
    np.testing.assert_allclose(vel, vel7[:6])
    np.testing.assert_allclose(tau, np.full(6, 1.7))
    assert kp == [10., 21., 21., 16., 13., 1.]
    assert kd == [1., 2., 2., .9, .8, .1]

    # Default HUMAN gravity comp: gripper kp=0, damping only, no force-feedback kick
    l_dev = Mock(motor_count=6)
    l_states = [SimpleNamespace(fault=0, time=10, position=.2, velocity=.5, torque=0.) for _ in range(7)]
    l_dev.get_current_state.return_value = l_states[:6]
    l_dev.get_current_state_gripper.return_value = l_states[-1]
    l_dev.get_Gravity.return_value = np.zeros(6)
    l_dev.get_friction_compensation.return_value = np.zeros(6)
    l_dev.gripper_control_MIT.return_value = True
    l_dev.pos_vel_tqe_kp_kd.return_value = True
    leader = LeaderDriver(cfg, False, l_dev)
    _, lv = leader.feedback()
    leader.send_gravity_comp(lv, follower_gripper_torque=.8)
    g_pos, g_vel, g_tau, g_kp, g_kd = l_dev.gripper_control_MIT.call_args.args
    assert (g_pos, g_vel, g_tau, g_kp, g_kd) == (1.5, 0, 0., 0., .02)
    assert l_dev.gripper_control_MIT.call_args.kwargs == {'send': False}

    # Optional gripper force feedback + spring when explicitly enabled
    cfg_fb = config('dagger.follower_teleop_mode=mit', 'dagger.gripper_spring_kp=0.2',
                    'dagger.leader_gripper_force_feedback=0.5')
    l_dev.get_friction_compensation.side_effect = [np.array(.06), np.zeros(6)]
    leader_fb = LeaderDriver(cfg_fb, False, l_dev)
    _, lv = leader_fb.feedback()
    leader_fb.send_gravity_comp(lv, follower_gripper_torque=.8)
    # 0.06 - 0.8 * 0.5 = -0.34
    g_pos, g_vel, g_tau, g_kp, g_kd = l_dev.gripper_control_MIT.call_args.args
    assert (g_pos, g_vel, g_kp, g_kd) == (1.5, 0, .2, .02)
    assert g_tau == pytest.approx(-.34)
    assert l_dev.gripper_control_MIT.call_args.kwargs == {'send': False}


class MitRecordingFollower(SimulatedBackend):
    def __init__(self, config, dry_run, sdk):
        super().__init__(config, dry_run, sdk)
        self.mit_calls = 0
        self.posvel_calls = 0

    def send(self, target, velocity, homing):
        self.posvel_calls += 1

    def send_mit(self, target7, vel7, dagger):
        self.mit_calls += 1
        self.v = np.asarray(vel7, float).copy()

    def stop(self):
        Path(os.environ['DUAL_TRACE'], 'follower.counts').write_text(
            json.dumps(dict(mit=self.mit_calls, posvel=self.posvel_calls)))


def _fast_hand(tick):
    if 120 <= tick <= 240:
        t = (tick - 120) / 180.
        return np.array([0., 0., 0., 0., 0., min(1.0, 2.5 * t), 1.2])
    return None


class FastMitLeader(SimulatedLeaderBackend):
    def __init__(self, c, dry):
        super().__init__(c, dry, hand=_fast_hand)


def test_mit_teleop_high_freq_and_clean_handback_from_high_speed(tmp_path, monkeypatch):
    monkeypatch.setenv('DUAL_TRACE', str(tmp_path))
    cfg = config(f'recorder.log_root={tmp_path}', 'session.max_steps=60', 'trajectory.execute_steps=5',
                 'trajectory.rtc_delay_steps=3', 'dagger.follower_teleop_mode=mit',
                 'robot.return_to_zero_on_exit=true')
    trigger = ScriptedTrigger([(5, 'takeover'), (35, 'handback'), (55, 'end_success')])
    server = Loopback(cfg, on_predict=lambda rtc: time.sleep(.005))
    robot = RobotProcess(cfg, backend_factory=MitRecordingFollower, leader_factory=FastMitLeader)
    try:
        with patch('deploy.panthera.robot.RobotProcess', return_value=robot):
            run('dagger', cfg, interactive=False, trigger=trigger)
    finally:
        server.close()

    counts = json.loads((tmp_path / 'follower.counts').read_text())
    ep_dir = next(p for p in tmp_path.iterdir() if p.is_dir())
    rows = [json.loads(l) for l in (ep_dir / 'rollout.jsonl').read_text().splitlines()]
    commands = [r for r in rows if r['event'] == 'command']
    human = [r for r in commands if r['action_source'] == 'human']
    policy = [r for r in commands if r['action_source'] == 'policy']
    assert len(human) >= 15 and policy and policy[-1]['step'] > human[-1]['step']
    # In HUMAN MIT mode, follower runs at servo_hz (180 Hz = 6x the 30 Hz log rate)
    assert counts['mit'] >= 4 * len(human) and counts['posvel'] > 0
    # MIT mode did not clip fast J6 velocity to teleop_velocity=0.8
    assert max(abs(r['velocity_sdk'][5]) for r in human) > 1.5


def test_aligning_keeps_leader_gripper_on_commanded_pose_and_human_uses_zero_kp():
    from types import SimpleNamespace
    from deploy.panthera.leader import LeaderDriver
    cfg = config('dagger.follower_teleop_mode=mit')
    ctrl = control(cfg)
    l_dev = Mock(motor_count=6)
    l_states = [SimpleNamespace(fault=0, time=10, position=.1, velocity=0., torque=0.) for _ in range(7)]
    l_dev.get_current_state.return_value = l_states[:6]
    l_dev.get_current_state_gripper.return_value = l_states[-1]
    l_dev.get_Gravity.return_value = np.zeros(6)
    l_dev.get_friction_compensation.return_value = np.zeros(6)
    l_dev.gripper_control_MIT.return_value = True
    l_dev.pos_vel_tqe_kp_kd.return_value = True
    leader = LeaderDriver(cfg, False, l_dev)
    lq, lv = leader.feedback()
    ctrl.q = np.r_[np.zeros(6), .05]
    measured = np.r_[np.zeros(6), .95]  # Bottle blocking follower gripper
    ctrl.mode = 'ALIGNING'
    ctrl.leader_target = np.r_[np.zeros(6), .05]
    ctrl.leader_tick(leader, lq, lv, measured, follower_gripper_torque=-1.2)
    g_pos, _, g_tau, g_kp, g_kd = l_dev.gripper_control_MIT.call_args.args
    assert g_pos == pytest.approx(.05) and (g_tau, g_kp, g_kd) == (0., .2, .02)
    _, _, _, a_kp, a_kd = l_dev.pos_vel_tqe_kp_kd.call_args.args
    np.testing.assert_allclose(a_kp, [k * cfg.dagger.align_kp_scale for k in cfg.dagger.shadow_kp])
    np.testing.assert_allclose(a_kd, [k * cfg.dagger.align_kp_scale for k in cfg.dagger.shadow_kd])
    ctrl.mode = 'HUMAN'
    ctrl.leader_tick(leader, lq, lv, measured, follower_gripper_torque=-1.2)
    _, _, g_tau, g_kp, g_kd = l_dev.gripper_control_MIT.call_args.args
    assert (g_tau, g_kp, g_kd) == (0., 0., .02)


def test_mit_all_never_switches_to_posvel_and_interpolates(tmp_path, monkeypatch):
    monkeypatch.setenv('DUAL_TRACE', str(tmp_path))
    cfg = config(f'recorder.log_root={tmp_path}', 'session.max_steps=65', 'trajectory.execute_steps=5',
                 'trajectory.rtc_delay_steps=3', 'dagger.follower_teleop_mode=mit_all',
                 'robot.return_to_zero_on_exit=true')
    trigger = ScriptedTrigger([(8, 'takeover'), (35, 'handback'), (60, 'end_success')])
    server = Loopback(cfg, on_predict=lambda rtc: time.sleep(.005))
    robot = RobotProcess(cfg, backend_factory=MitRecordingFollower, leader_factory=FastMitLeader)
    try:
        with patch('deploy.panthera.robot.RobotProcess', return_value=robot):
            run('dagger', cfg, interactive=False, trigger=trigger)
    finally:
        server.close()

    counts = json.loads((tmp_path / 'follower.counts').read_text())
    ep_dir = next(p for p in tmp_path.iterdir() if p.is_dir())
    rows = [json.loads(l) for l in (ep_dir / 'rollout.jsonl').read_text().splitlines()]
    commands = [r for r in rows if r['event'] == 'command']
    human = [r for r in commands if r['action_source'] == 'human']
    policy = [r for r in commands if r['action_source'] == 'policy']
    assert human and policy and policy[0]['step'] < human[0]['step'] < human[-1]['step'] < policy[-1]['step']
    assert counts['posvel'] == 0
    assert counts['mit'] >= 5 * len(commands)


def test_handback_preserves_commanded_gripper_for_controller_and_policy():
    cfg = config('dagger.follower_teleop_mode=mit_all')
    ctrl = control(cfg)
    now = time.monotonic_ns()
    ctrl.begin('dagger', now)
    ctrl.mode = 'HUMAN'
    # Human squeezes gripper to 0.05 while bottle blocks follower at 1.05
    measured = np.array([.1, 1.5, 1.1, -.4, .2, .2, 1.05])
    leader = np.array([.12, 1.48, 1.12, -.38, .21, .21, .05])
    ctrl.follower_tick(now, measured, leader, False, leader_vel=np.zeros(7), follower_vel=np.zeros(7))
    assert ctrl.q[6] == pytest.approx(.05)
    # Switch to HANDING_BACK: 6 arm joints rebase to measured[:6], gripper target stays at 0.05
    ctrl.request('handback', now + ctrl.buffer.period_ns)
    row = ctrl.follower_tick(now + ctrl.buffer.period_ns, measured, leader, False,
                             leader_vel=np.zeros(7), follower_vel=np.zeros(7))
    np.testing.assert_allclose(ctrl.q[:6], measured[:6], atol=1e-6)
    assert ctrl.q[6] == pytest.approx(.05)
    assert row['applied_sdk'][6] == pytest.approx(.05)


@pytest.mark.parametrize('teleop_mode,open_on_start', [('pos_vel', True), ('mit_all', True), ('mit_all', False)])
def test_dagger_open_gripper_on_start_and_home_preserves_closed_gripper(tmp_path, monkeypatch, teleop_mode, open_on_start):
    monkeypatch.setenv('DUAL_TRACE', str(tmp_path))
    cfg = config(f'recorder.log_root={tmp_path}', 'session.max_steps=10', 'trajectory.execute_steps=5',
                 'trajectory.rtc_delay_steps=2', f'dagger.follower_teleop_mode={teleop_mode}',
                 f'robot.open_gripper_on_start={str(open_on_start).lower()}',
                 'robot.return_to_zero_on_exit=true')
    server = Loopback(cfg, on_predict=lambda rtc: time.sleep(.005))
    robot = RobotProcess(cfg, backend_factory=MitRecordingFollower)
    try:
        with patch('deploy.panthera.robot.RobotProcess', return_value=robot):
            run('dagger', cfg, interactive=False, trigger=ScriptedTrigger([(5, 'end_success')]))
    finally:
        server.close()

    episode_reqs = [obs for obs, _, seed in server.requests if seed != 0]
    assert episode_reqs
    qpos = np.load(io.BytesIO(episode_reqs[0]['qpos']['data']), allow_pickle=False)
    assert qpos[6] == pytest.approx(1.0 if open_on_start else 0.0)
    counts = json.loads((tmp_path / 'follower.counts').read_text())
    if teleop_mode == 'mit_all':
        assert counts['posvel'] == 0 and counts['mit'] > 0
    else:
        assert counts['posvel'] > 0

    # Exit HOMING must preserve a closed gripper (never open and drop a held object).
    ctrl = control(cfg)
    now = time.monotonic_ns()
    closed_pose = np.array([.1, .2, 0., 0., 0., 0., cfg.robot.gripper_closed])
    ctrl.q = closed_pose.copy()
    ctrl.change('HOMING', now)
    ctrl.follower_tick(now, closed_pose, closed_pose, False, home_follower=True)
    assert ctrl.q[6] == pytest.approx(cfg.robot.gripper_closed)


class StictionFollower(SimulatedBackend):
    def feedback(self, last_target):
        q = super().feedback(last_target)
        # Simulate 0.05 rad static friction residual near zero on J6 under MIT impedance.
        q[5] = q[5] + (.05 if abs(q[5]) < .05 else 0.)
        return q


class StictionLeader(SimulatedLeaderBackend):
    def feedback(self):
        q, v = super().feedback()
        q = q.copy()
        q[5] = q[5] + (.05 if abs(q[5]) < .05 else 0.)
        return q, v


def test_mit_stiction_homing_succeeds_with_dagger_tolerance_and_reports_diagnostics():
    dagger_yaml = DeployConfig.load(Path('deploy/configs/openpi_panthera_15000_dagger.yaml'),
                                    overrides=['robot.simulated=true', 'dagger.leader_simulated=true'])
    assert dagger_yaml.robot.return_zero_tolerance == pytest.approx(.08)

    ok_cfg = config('dagger.follower_teleop_mode=mit_all', 'robot.return_zero_tolerance=0.08',
                    'robot.return_zero_timeout_s=2')
    robot = RobotProcess(ok_cfg, backend_factory=StictionFollower, leader_factory=StictionLeader)
    try:
        robot.home()
        assert robot.snapshot()['health'] == Health.READY
    finally:
        robot.close(return_to_zero=False)

    tight_cfg = config('dagger.follower_teleop_mode=mit_all', 'robot.return_zero_tolerance=0.03',
                       'robot.return_zero_timeout_s=0.35')
    robot = RobotProcess(tight_cfg, backend_factory=StictionFollower, leader_factory=StictionLeader)
    with pytest.raises(TimeoutError, match=r'Dual arm parking timed out.*follower=.*leader='):
        try:
            robot.home()
        finally:
            robot.close(return_to_zero=False)


def test_leader_homing_is_slow_smooth_and_synced_with_follower():
    cfg = config('robot.return_zero_velocity=0.3', 'robot.command_velocity=0.3',
                 'robot.command_acceleration=1.5', 'dagger.align_velocity=1.0')
    divisor = cfg.dagger.servo_hz // cfg.robot.control_hz
    dt_l = 1.0 / cfg.dagger.servo_hz
    dt_f = 1.0 / cfg.robot.control_hz

    # Case 1: Both arms start from the same non-zero pose -> move in lockstep at <= 0.3 rad/s.
    ctrl = control(cfg)
    now = time.monotonic_ns()
    start = np.array([-.3, 1.2, .9, -.2, .1, -.1, .8])
    ctrl.q = start.copy()
    ctrl.leader_target = start.copy()
    ctrl.change('HOMING', now)
    leader = SimulatedLeaderBackend(cfg, False)
    leader.q = start.copy()
    max_leader_vel = 0.0
    max_desync = 0.0
    prev_target = start.copy()
    for step in range(int(6.0 * cfg.robot.control_hz)):
        ctrl.follower_tick(now + step * ctrl.buffer.period_ns, ctrl.q.copy(), leader.q, False,
                           home_follower=True, leader_active=True)
        for _ in range(divisor):
            ctrl.leader_tick(leader, leader.q, np.zeros(7), ctrl.q, home_follower=True)
            vel = np.max(np.abs(ctrl.leader_target[:6] - prev_target[:6])) / dt_l
            max_leader_vel = max(max_leader_vel, vel)
            prev_target = ctrl.leader_target.copy()
            leader.q = ctrl.leader_target.copy()
        max_desync = max(max_desync, float(np.max(np.abs(ctrl.q[:6] - ctrl.leader_target[:6]))))
    assert max_leader_vel <= cfg.robot.return_zero_velocity + 1e-6
    assert max_desync < 0.02
    np.testing.assert_allclose(ctrl.q[:6], 0.0, atol=1e-9)
    np.testing.assert_allclose(ctrl.leader_target[:6], 0.0, atol=1e-9)

    # Case 2: Leader closer to zero (0.6 rad) than follower (1.2 rad) -> leader slows to ~0.15 rad/s and finishes together.
    ctrl2 = control(cfg)
    f_start = np.array([0., 1.2, 0., 0., 0., 0., .5])
    l_start = np.array([0., .6, 0., 0., 0., 0., .5])
    ctrl2.q = f_start.copy()
    ctrl2.leader_target = l_start.copy()
    ctrl2.change('HOMING', now)
    leader2 = SimulatedLeaderBackend(cfg, False)
    leader2.q = l_start.copy()
    f_done = l_done = None
    max_l2_vel = 0.0
    prev_l2 = l_start.copy()
    for step in range(int(6.0 * cfg.robot.control_hz)):
        ctrl2.follower_tick(now + step * ctrl2.buffer.period_ns, ctrl2.q.copy(), leader2.q, False,
                            home_follower=True, leader_active=True)
        for _ in range(divisor):
            ctrl2.leader_tick(leader2, leader2.q, np.zeros(7), ctrl2.q, home_follower=True)
            max_l2_vel = max(max_l2_vel, float(np.max(np.abs(ctrl2.leader_target[:6] - prev_l2[:6])) / dt_l))
            prev_l2 = ctrl2.leader_target.copy()
            leader2.q = ctrl2.leader_target.copy()
        if f_done is None and np.max(np.abs(ctrl2.q[:6])) <= 1e-9:
            f_done = step * dt_f
        if l_done is None and np.max(np.abs(ctrl2.leader_target[:6])) <= 1e-9:
            l_done = step * dt_f
    assert max_l2_vel <= 0.15 + 1e-6
    assert f_done is not None and l_done is not None
    assert abs(f_done - l_done) < 0.25


def test_armed_waits_for_leader_motion_holds_impedance_and_supports_cancel():
    from types import SimpleNamespace
    from deploy.panthera.leader import LeaderDriver

    # Default DAgger YAML enables ARMED with steady anti-droop impedance parameters.
    dagger_yaml = DeployConfig.load(Path('deploy/configs/openpi_panthera_15000_dagger.yaml'),
                                    overrides=['robot.simulated=true', 'dagger.leader_simulated=true'])
    assert dagger_yaml.dagger.align_tolerance_rad == pytest.approx(.12)
    assert dagger_yaml.dagger.align_kp_scale == pytest.approx(1.5)
    assert dagger_yaml.dagger.wait_for_leader_motion is True
    assert dagger_yaml.dagger.armed_joint_threshold_rad == pytest.approx(.025)
    assert dagger_yaml.dagger.armed_gripper_threshold_rad == pytest.approx(.05)
    assert dagger_yaml.dagger.armed_motion_time_s == pytest.approx(.02)
    assert dagger_yaml.dagger.armed_kp_scale == pytest.approx(.5)

    cfg = config('dagger.wait_for_leader_motion=true', 'dagger.armed_joint_threshold_rad=0.06',
                 'dagger.armed_gripper_threshold_rad=0.12', 'dagger.armed_motion_time_s=0.10',
                 'dagger.armed_kp_scale=0.6')
    ctrl = control(cfg)
    period = ctrl.buffer.period_ns
    now = 0
    pose = np.array([.1, .2, .1, 0., 0., 0., .8])

    # 1. DAgger takeover enters ALIGNING -> ARMED and stays ARMED while leader is stationary or jitters.
    ctrl.begin('dagger', now)
    ctrl.follower_tick(now, pose, pose, False)
    ctrl.request('takeover', now + period)
    row_align = ctrl.follower_tick(now + period, pose, pose, False)
    assert row_align['action_source'] == 'aligning' and ctrl.mode == 'ALIGNING'
    row_armed = ctrl.follower_tick(now + 2 * period, pose, pose, False)
    assert ctrl.mode == 'ARMED' and not ctrl.can_infer()
    assert row_armed['action_source'] == 'armed' and not row_armed['is_intervention'] and row_armed['action_sdk'] is None

    # Verify leader uses scaled impedance (anti-droop) anchored at armed_anchor.
    l_dev = Mock(motor_count=6)
    l_states = [SimpleNamespace(fault=0, time=10, position=float(v), velocity=0., torque=0.) for v in pose]
    l_dev.get_current_state.return_value = l_states[:6]
    l_dev.get_current_state_gripper.return_value = l_states[-1]
    l_dev.get_Gravity.return_value = np.zeros(6)
    l_dev.get_friction_compensation.return_value = np.zeros(6)
    l_dev.gripper_control_MIT.return_value = True
    l_dev.pos_vel_tqe_kp_kd.return_value = True
    leader = LeaderDriver(cfg, False, l_dev)
    lq, lv = leader.feedback()
    ctrl.leader_tick(leader, lq, lv, pose)
    arm_pos, _, _, kp, kd = l_dev.pos_vel_tqe_kp_kd.call_args.args
    np.testing.assert_allclose(arm_pos, pose[:6])
    np.testing.assert_allclose(kp, [k * .6 for k in cfg.dagger.shadow_kp])
    np.testing.assert_allclose(kd, [k * .6 for k in cfg.dagger.shadow_kd])
    g_pos, _, _, g_kp, g_kd = l_dev.gripper_control_MIT.call_args.args
    assert g_pos == pytest.approx(pose[6])
    assert g_kp == pytest.approx(cfg.dagger.gripper_shadow_kp * .6)
    assert g_kd == pytest.approx(cfg.dagger.gripper_shadow_kd * .6)

    # Sub-threshold drift (0.04 rad) and short spike (< 0.10 s) must NOT trigger HUMAN.
    sub_pose = pose.copy()
    sub_pose[0] += .04
    for k in range(3, 10):
        row = ctrl.follower_tick(now + k * period, pose, sub_pose, False)
        assert ctrl.mode == 'ARMED' and row['action_source'] == 'armed'
    moved_pose = pose.copy()
    moved_pose[0] += .08
    # Two ticks (~33 ms elapsed) then return to anchor resets debounce.
    ctrl.follower_tick(now + 10 * period, pose, moved_pose, False)
    ctrl.follower_tick(now + 11 * period, pose, moved_pose, False)
    assert ctrl.mode == 'ARMED'
    ctrl.follower_tick(now + 12 * period, pose, pose, False)
    assert ctrl.mode == 'ARMED' and ctrl.armed_moved_since is None

    # Sustained joint displacement >= 0.10 s triggers HUMAN and switches leader to gravity comp.
    for k in range(13, 18):
        row = ctrl.follower_tick(now + k * period, pose, moved_pose, False)
        if ctrl.mode == 'HUMAN':
            break
    assert ctrl.mode == 'HUMAN' and row['action_source'] == 'human' and row['is_intervention']
    assert row['action_sdk'] == moved_pose.tolist()
    ctrl.leader_tick(leader, moved_pose, np.zeros(7), pose)
    _, _, _, kp_h, kd_h = l_dev.pos_vel_tqe_kp_kd.call_args.args
    assert not np.any([kp_h, kd_h])

    # 2. Pressing handback directly from ARMED returns to HANDING_BACK without recording human frames.
    ctrl2 = control(cfg)
    ctrl2.begin('dagger', now)
    ctrl2.follower_tick(now, pose, pose, False)
    ctrl2.request('takeover', now + period)
    ctrl2.follower_tick(now + period, pose, pose, False)
    ctrl2.follower_tick(now + 2 * period, pose, pose, False)
    assert ctrl2.mode == 'ARMED'
    ctrl2.request('handback', now + 3 * period)
    row_hb = ctrl2.follower_tick(now + 3 * period, pose, pose, False)
    assert ctrl2.mode == 'HANDING_BACK' and row_hb['action_source'] == 'braking' and ctrl2.can_infer()

    # 3. Teleop mode also enters ARMED first, ignores handback, and triggers on gripper motion too.
    ctrl3 = control(cfg)
    ctrl3.begin('teleop', now)
    ctrl3.follower_tick(now, pose, pose, False)
    ctrl3.follower_tick(now + period, pose, pose, False)
    assert ctrl3.mode == 'ARMED'
    ctrl3.request('handback', now + 2 * period)
    assert ctrl3.mode == 'ARMED'
    grip_moved = pose.copy()
    grip_moved[6] += .15
    for k in range(2, 8):
        row = ctrl3.follower_tick(now + k * period, pose, grip_moved, False)
        if ctrl3.mode == 'HUMAN':
            break
    assert ctrl3.mode == 'HUMAN' and row['action_source'] == 'human'

    # 4. auto_takeover skips ARMED because the operator is already moving the leader.
    cfg_auto = config('dagger.wait_for_leader_motion=true', 'dagger.auto_takeover=true',
                      'dagger.grab_time_s=0.05', 'dagger.align_tolerance_rad=0.25')
    ctrl4 = control(cfg_auto)
    ctrl4.begin('dagger', now)
    ctrl4.leader_target = np.zeros(7)
    pulled = np.array([.2, 0., 0., 0., 0., 0., 0.])
    for k in range(8):
        ctrl4.follower_tick(now + k * period, np.zeros(7), pulled, False)
        if ctrl4.mode == 'HUMAN':
            break
    assert ctrl4.mode == 'HUMAN'

    # 5. 180 Hz sub-tick detection triggers in ~22 ms (4 servo ticks) before the next 30 Hz control tick.
    cfg_fast = config('dagger.wait_for_leader_motion=true', 'dagger.armed_joint_threshold_rad=0.02',
                      'dagger.armed_motion_time_s=0.02', 'dagger.armed_kp_scale=0.4')
    ctrl5 = control(cfg_fast)
    servo_ns = round(1e9 / cfg_fast.dagger.servo_hz)
    ctrl5.begin('dagger', 0)
    ctrl5.follower_tick(0, pose, pose, False)
    ctrl5.request('takeover', period)
    ctrl5.follower_tick(period, pose, pose, False)
    ctrl5.follower_tick(2 * period, pose, pose, False)
    assert ctrl5.mode == 'ARMED'
    small_push = pose.copy()
    small_push[0] += .025
    # Sub-ticks 1..4 (elapsed 0..16.7 ms < 20 ms) stay ARMED; sub-tick 5 (22.2 ms >= 20 ms, < 33.3 ms) triggers HUMAN!
    assert not ctrl5.check_armed_motion(2 * period + 1 * servo_ns, small_push)
    assert not ctrl5.check_armed_motion(2 * period + 2 * servo_ns, small_push)
    assert not ctrl5.check_armed_motion(2 * period + 3 * servo_ns, small_push)
    assert not ctrl5.check_armed_motion(2 * period + 4 * servo_ns, small_push)
    assert ctrl5.mode == 'ARMED'
    assert ctrl5.check_armed_motion(2 * period + 5 * servo_ns, small_push)
    assert ctrl5.mode == 'HUMAN'


class DelayedMotionLeader(SimulatedLeaderBackend):
    """Holds still for 60 servo ticks (~0.33 s) in ARMED, pushes joint 0 by +0.12 rad for 120 ticks, then releases."""
    def __init__(self, c, dry):
        super().__init__(c, dry)
        self.armed_ticks = 0
        self.armed_anchor = None
        self.push_ticks = 0

    def send_impedance(self, target7, kp, kd, tau_ff=None, *, gripper_kp=None, gripper_kd=None, gripper_tau_ff=0.):
        super().send_impedance(target7, kp, kd, tau_ff, gripper_kp=gripper_kp, gripper_kd=gripper_kd,
                               gripper_tau_ff=gripper_tau_ff)
        if np.allclose(kp, [k * self.d.armed_kp_scale for k in self.d.shadow_kp]):
            self.armed_ticks += 1
            if self.armed_anchor is None:
                self.armed_anchor = target7.copy()

    def feedback(self):
        if self.armed_anchor is not None and self.armed_ticks >= 60 and self.push_ticks < 120:
            self.push_ticks += 1
            previous = self.q.copy()
            self.q = self.armed_anchor.copy()
            self.q[0] += .12
            self.tick += 1
            return self.q.copy(), (self.q - previous) * self.d.servo_hz
        return super().feedback()


def test_armed_end_to_end_dagger_recording_excludes_armed_frames(tmp_path, capsys):
    cfg = config(f'recorder.log_root={tmp_path}', 'session.max_steps=65', 'trajectory.execute_steps=5',
                 'trajectory.rtc_delay_steps=3', 'dagger.follower_teleop_mode=mit_all',
                 'dagger.wait_for_leader_motion=true', 'dagger.armed_joint_threshold_rad=0.02',
                 'dagger.armed_motion_time_s=0.02', 'dagger.armed_kp_scale=0.4',
                 'dagger.trigger_backend=keyboard', 'robot.return_to_zero_on_exit=false')
    trigger = ScriptedTrigger([(6, 'takeover'), (58, 'end_success')])
    server = Loopback(cfg, on_predict=lambda rtc: time.sleep(.005))
    robot = RobotProcess(cfg, leader_factory=DelayedMotionLeader)
    try:
        with patch('deploy.panthera.robot.RobotProcess', return_value=robot):
            run('dagger', cfg, interactive=False, trigger=trigger)
    finally:
        server.close()

    out = capsys.readouterr().out
    assert 'ALIGNING -> ARMED' in out and 'ARMED -> HUMAN' in out
    directory, = tmp_path.iterdir()
    rows = [json.loads(l) for l in (directory / 'rollout.jsonl').read_text().splitlines()]
    commands = [r for r in rows if r['event'] == 'command']
    armed = [r for r in commands if r['action_source'] == 'armed']
    human = [r for r in commands if r['action_source'] == 'human']
    assert len(armed) >= 5 and len(human) >= 5
    assert armed[-1]['step'] < human[0]['step']
    assert all(not r['is_intervention'] and r['action_sdk'] is None for r in armed)
    meta = json.loads((directory / 'episode_meta.json').read_text())
    assert meta['human_steps'] == len(human)
    assert any(seg['source'] == 'armed' for seg in meta['segments'])
