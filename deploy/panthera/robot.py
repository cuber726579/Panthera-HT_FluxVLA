"""One spawned process owns all SDK calls and the monotonic servo loop."""
from contextlib import ExitStack, contextmanager, suppress
from enum import IntEnum
import glob
import logging
import math
import multiprocessing as mp
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
import queue
import shutil
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import yaml

from .config import motor_parameters, serial_ids
from .leader import MotorFeedback, SDKLeaderBackend, SimulatedLeaderBackend
from .trajectory import JointMapping, SafetyProjector, TrajectoryBuffer, acceleration_step, vector


class Health(IntEnum):
    STARTING = 0
    READY = 1
    BRAKING = 2
    HOMING = 3
    STOPPED = 4
    FAULT = 5


_STATE = np.dtype([('measured', 'f8', 7), ('last_target', 'f8', 7), ('velocity', 'f8', 6),
                   ('cursor', 'i8'), ('tick_ns', 'i8'), ('remaining', 'i8'), ('resync', '?'), ('health', 'i4'),
                   ('reason', 'S512'), ('control_mode', 'U16'), ('leader_measured', 'f8', 7),
                   ('leader_target', 'f8', 7), ('segment_id', 'i8'), ('hold_reason', 'U48'), ('step', 'i8')])


def sdk_serial_ports(motor_config):
    """Mirror this SDK's USB VID/PID filter without opening serial devices."""
    valid_vendors = {0xFAE1} if motor_config['board_special_flag'] else {0xCAF1, 0xCAE1}
    ports = []
    for name in sorted(glob.glob(motor_config['Serial_Type'] + '*')):
        sysfs = Path('/sys/class/tty') / Path(name).resolve().name / 'device'
        for parent in sysfs.resolve().parents:
            vendor, product = parent / 'idVendor', parent / 'idProduct'
            if vendor.is_file() and product.is_file():
                if int(vendor.read_text().strip(), 16) in valid_vendors and int(product.read_text().strip(), 16) == 0xFFFF:
                    ports.append(name)
                break
    return ports


def usb_identity(port):
    device = (Path('/sys/class/tty') / Path(port).resolve().name / 'device').resolve()
    for parent in (device, *device.parents):
        if (parent / 'idVendor').is_file():
            def read(name):
                path = parent / name
                return path.read_text().strip() if path.is_file() else ''
            return dict(vid=read('idVendor'), pid=read('idProduct'), serial=read('serial'), path=str(parent))
    return {}


def selected_ports(path, sdk):
    motors = motor_parameters(path, sdk)
    ports = sdk_serial_ports(motors)
    ids = serial_ids(motors)
    if not ids or min(ids) < 1 or max(ids) > len(ports):
        raise RuntimeError(f'SDK serial IDs {ids} cannot select from {ports}')
    return [ports[i - 1] for i in sorted(ids)]


def check_owners(ports):
    if not shutil.which('fuser'):
        raise RuntimeError('fuser required to check serial ownership')
    owners = subprocess.run(['fuser', *ports], capture_output=True, text=True, timeout=5)
    if owners.returncode != 1 or owners.stdout.strip() or owners.stderr.strip():
        raise RuntimeError(f'SDK serial ports busy or ownership unknown: {owners.stdout} {owners.stderr}')


def preflight(config, sdk):
    selected_ports(config.robot_config, sdk)
    check_owners(sdk_serial_ports(motor_parameters(config.robot_config, sdk)))


def preflight_dual(config, follower, leader):
    ports = []
    for simulated, path, sdk in (
            (config.robot.simulated, config.robot.robot_config, follower),
            (config.dagger.leader_simulated, config.dagger.leader_config, leader)):
        if not simulated:
            ports.extend(selected_ports(path, sdk))
    if len({Path(p).resolve() for p in ports}) != len(ports):
        raise RuntimeError('Leader and follower select the same physical port')
    if ports:
        check_owners(ports)


class FollowerDriver:
    def __init__(self, config, dry_run, robot):
        self.config, self.dry_run, self.robot = config, dry_run, robot
        self.monitor = MotorFeedback(config.feedback_timeout_s)
        self.q = None
        self.v = np.zeros(7)
        self.tau = np.zeros(7)

    def start(self):
        if self.robot.motor_count != 6:
            raise ValueError('Expected six arm motors')
        if not self.dry_run:
            self.robot.set_timeout(self.config.motor_timeout_ms)
            self.robot.motor_send_cmd()

    def feedback(self, last_target):
        states = self.monitor.read(self.robot)
        if states is not None:
            self.v = vector([getattr(s, 'velocity', 0.) for s in states], 7, 'follower velocities')
            self.tau = vector([getattr(s, 'torque', 0.) for s in states], 7, 'follower torques')
            self.q = vector([s.position for s in states], 7, 'motor feedback')
            return self.q.copy()

    def send(self, target, velocity, homing):
        if self.dry_run:
            return
        r = self.config
        if not self.robot.Joint_Pos_Vel(target[:6], velocity, r.max_torque, iswait=False):
            raise RuntimeError('SDK rejected joint command')
        if not self.robot.gripper_control(target[6], 0. if homing else r.gripper_velocity, r.gripper_torque):
            raise RuntimeError('SDK rejected gripper command')

    def send_mit(self, target7, vel7, dagger):
        if self.dry_run:
            return
        friction = self.robot.get_friction_compensation(
            self.v[:6], dagger.friction_coulomb, dagger.friction_viscous, dagger.friction_vel_threshold)
        limit = np.asarray(dagger.follower_gravity_torque_limit)
        tau = np.clip(self.robot.get_Gravity() + np.asarray(friction), -limit, limit)
        kp, kd = dagger.follower_teleop_gripper_kp, dagger.follower_teleop_gripper_kd
        grip_pos, grip_vel = float(target7[6]), float(vel7[6])
        if kp > 0 and self.q is not None:
            delta = dagger.follower_teleop_gripper_torque / kp
            clamped = float(np.clip(grip_pos, self.q[6] - delta, self.q[6] + delta))
            if clamped != grip_pos:
                # Match measured velocity when moving toward target so kd does not brake
                # free motion; zero velocity when stalled on an object or reversing.
                grip_vel = float(self.v[6]) if (clamped - self.q[6]) * self.v[6] > 0 else 0.
                grip_pos = clamped
        if not self.robot.gripper_control_MIT(grip_pos, grip_vel, 0., kp, kd, send=False):
            raise RuntimeError('SDK rejected follower gripper MIT command')
        if not self.robot.pos_vel_tqe_kp_kd(
                target7[:6], vel7[:6], tau, dagger.follower_teleop_kp, dagger.follower_teleop_kd):
            raise RuntimeError('SDK rejected follower joint MIT command')

    def stop(self):
        if not self.dry_run:
            self.robot.set_stop()


class SDKBackend(FollowerDriver):
    def __init__(self, config, dry_run, sdk, *, prechecked=False):
        if not prechecked:
            preflight(config, sdk)
        sys.path.insert(0, str(Path(config.sdk_root) / 'panthera_python/scripts'))
        from Panthera_lib import Panthera
        super().__init__(config, dry_run, Panthera(config.robot_config))


class SimulatedBackend:
    def __init__(self, config, dry_run, sdk):
        self.initial = np.r_[np.zeros(6), config.gripper_closed]
        self.v = np.zeros(7)
        self.tau = np.zeros(7)

    def start(self):
        pass

    def feedback(self, last_target):
        return self.initial.copy() if last_target is None else last_target.copy()

    def send(self, target, velocity, homing):
        pass

    def send_mit(self, target7, vel7, dagger):
        pass

    def stop(self):
        pass


def _mit_params(robot):
    return SimpleNamespace(
        follower_teleop_kp=robot.mit_kp,
        follower_teleop_kd=robot.mit_kd,
        follower_teleop_gripper_kp=robot.mit_gripper_kp,
        follower_teleop_gripper_kd=robot.mit_gripper_kd,
        follower_teleop_gripper_torque=robot.mit_gripper_torque,
        follower_gravity_torque_limit=robot.mit_gravity_torque_limit,
        friction_coulomb=robot.mit_friction_coulomb,
        friction_viscous=robot.mit_friction_viscous,
        friction_vel_threshold=robot.mit_friction_vel_threshold,
    )


def _advance_tick(now, major_tick, index, divisor, control_period_ns):
    """Advance sub-tick index while staying phase-locked to the control-rate grid."""
    index = (index + 1) % divisor
    if index == 0:
        major_tick += control_period_ns
        if major_tick + control_period_ns <= now:
            major_tick = now
        return major_tick, major_tick, 0, major_tick
    next_major = major_tick + control_period_ns
    if now >= next_major:
        major_tick = next_major if next_major + control_period_ns > now else now
        return major_tick, major_tick, 0, major_tick
    tick = major_tick + (index * control_period_ns) // divisor
    return tick, major_tick, index, next_major


def _control(config, dry_run, factory, pipe, name, lock, events, cockpit=None):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    events.cancel_join_thread()
    memory = SharedMemory(name=name)
    state = np.ndarray((), dtype=_STATE, buffer=memory.buf)
    r = config.robot
    backend = None
    reason = ''
    try:
        sdk = yaml.safe_load(Path(r.robot_config).read_text())['robot']
        safety = SafetyProjector(r, **sdk['joint_limits'])
        buffer = TrajectoryBuffer(safety, JointMapping(r), config.session.max_steps, config.trajectory.horizon)
        backend = factory(r, dry_run, sdk)
        backend.start()
        mit_all = r.control_mode == 'mit_all'
        mit_params = _mit_params(r) if mit_all else None
        divisor = (r.servo_hz // r.control_hz) if mit_all else 1
        step_period_ns = round(1e9 / r.servo_hz) if mit_all else buffer.period_ns
        index = 0
        mit_interp = None
        target, velocity = None, np.zeros(6)
        phase, transition, settled = Health.STARTING, None, None
        go_home = False
        plan = 0
        feedback_stale = False
        major_tick = time.monotonic_ns()
        tick = major_tick
        next_control_tick = major_tick
        while True:
            if cockpit and not transition and cockpit[1].value and buffer.points:
                buffer.clear()
            if cockpit and transition:
                op, ident = transition
                interrupt = cockpit[1].value
                if (op == 'open_gripper' and interrupt) or (op == 'home' and interrupt == 2):
                    transition, settled, phase = ('hold', ident), None, Health.BRAKING
                    go_home = False
            now = time.monotonic_ns()
            if now >= tick:
                measured = backend.feedback(target)
                if measured is None and target is not None:
                    if not feedback_stale:
                        buffer.clear()
                        mit_interp = None
                        feedback_stale = True
                    if mit_all:
                        backend.send_mit(target, np.zeros(7), mit_params)
                    else:
                        backend.send(target, np.zeros(6), False)
                if measured is not None:
                    if feedback_stale:
                        buffer.clear()
                        target, velocity = measured.copy(), np.zeros(6)
                        mit_interp = None
                        feedback_stale = False
                    if np.any(measured[:6] < safety.lower) or np.any(measured[:6] > safety.upper):
                        raise ValueError('Measured joints outside hard limits')
                    if index == 0:
                        if target is None:
                            target, phase = measured.copy(), Health.READY
                        # In read-only mode track a virtual actuator while still monitoring every physical motor.
                        feedback = target if dry_run else measured
                        cursor = buffer.cursor
                        if transition is None:
                            q, v = buffer.step(now, target, velocity, feedback)
                        elif transition[0] == 'open_gripper':
                            if now >= end_ns:
                                raise TimeoutError('Open gripper timed out')
                            q, v = safety.brake(target, velocity)
                            grip_step = r.max_gripper_step * abs(r.gripper_open - r.gripper_closed)
                            delta = r.gripper_open - target[6]
                            q[6] = r.gripper_open if abs(delta) <= grip_step else target[6] + math.copysign(grip_step, delta)
                            safety.validate(q, v, target, velocity, feedback)
                        else:
                            if now >= end_ns:
                                raise TimeoutError('Return to zero timed out')
                            if phase == Health.BRAKING:
                                q, v = safety.brake(target, velocity)
                                if go_home and not np.any(v):
                                    phase = Health.HOMING
                            else:
                                q = target.copy()
                                q[:6], v = acceleration_step(
                                    np.zeros(6), target[:6], velocity, dt=1/r.control_hz,
                                    max_velocity=min(r.command_velocity, r.return_zero_velocity, r.max_joint_step*r.control_hz),
                                    acceleration=r.command_acceleration, lower=safety.lower, upper=safety.upper)
                            safety.validate(q, v, target, velocity, feedback)
                        if mit_all:
                            grip_vel = float((q[6] - target[6]) * r.control_hz)
                            mit_interp = (target.copy(), q.copy(), np.r_[v, grip_vel])
                            q_sub = mit_interp[0] + (mit_interp[1] - mit_interp[0]) / divisor
                            backend.send_mit(q_sub, mit_interp[2], mit_params)
                        else:
                            backend.send(q, v, transition is not None and transition[0] != 'open_gripper')
                        if buffer.cursor != cursor:
                            try:
                                events.put_nowait(dict(event='command', step=cursor, plan_version=plan,
                                                       host_monotonic_ns=now, requested_sdk=buffer.requested_sdk.tolist(),
                                                       sent_sdk=q.tolist(),
                                                       measured_sdk=measured.tolist(), velocity_sdk=v.tolist()))
                            except queue.Full:
                                pass
                        target, velocity = q, v
                        if transition is not None and transition[0] == 'open_gripper':
                            tol = min(.06, .05 * abs(r.gripper_open - r.gripper_closed))
                            finished = (not np.any(v) and abs(q[6] - r.gripper_open) <= 1e-9
                                        and abs(feedback[6] - r.gripper_open) <= tol)
                        else:
                            done = (transition and phase == Health.HOMING and max(abs(q[:6])) < 1e-9
                                    and max(abs(v)) < 1e-9 and max(abs(feedback[:6])) <= r.return_zero_tolerance)
                            settled = (settled or now) if done else None
                            held = transition is not None and not go_home and not np.any(v)
                            finished = held or (settled is not None and now - settled >= 200_000_000)
                        if finished:
                            finished_steps = buffer.cursor
                            buffer.cursor = plan = 0
                            if transition[0] != 'close':
                                phase = Health.READY
                        with lock:
                            state[()] = (measured, q, v, buffer.cursor, now, len(buffer.points), buffer.resync, phase,
                                         b'', '', np.zeros(7), np.zeros(7), 0, '', buffer.cursor)
                        if finished:
                            op, ident = transition
                            if op == 'close':
                                break
                            pipe.send((ident, finished_steps if cockpit else None))
                            transition, settled = None, None
                    elif mit_all and target is not None:
                        if mit_interp is not None:
                            q_sub = mit_interp[0] + ((index + 1) / divisor) * (mit_interp[1] - mit_interp[0])
                            vel_sub = mit_interp[2]
                        else:
                            q_sub = target.copy()
                            vel_sub = np.zeros(7)
                        backend.send_mit(q_sub, vel_sub, mit_params)
                done_ns = time.monotonic_ns()
                if target is not None:
                    tick, major_tick, index, next_control_tick = _advance_tick(
                        done_ns, major_tick, index, divisor, buffer.period_ns)
                else:
                    major_tick = done_ns + step_period_ns
                    tick = next_control_tick = major_tick
            if transition is not None and transition[0] != 'open_gripper':
                time.sleep(max(0, (tick - time.monotonic_ns()) / 1e9))
                continue
            if not pipe.poll(max(0, (tick - time.monotonic_ns()) / 1e9)):
                continue
            try:
                op, ident, args = pipe.recv()
            except EOFError:
                op, ident, args = 'close', None, ()
            if op == 'open_gripper':
                if target is None:
                    raise RuntimeError('Robot not initialized')
                go_home = False
                buffer.clear()
                transition, settled, phase = (op, ident), None, Health.BRAKING
                timeout_s = max(10., abs(r.gripper_open - r.gripper_closed) / max(r.gripper_velocity, .1) + 5.)
                end_ns = time.monotonic_ns() + int(timeout_s * 1e9)
            elif op in ('close', 'home', 'hold'):
                go_home = op == 'home' or (op == 'close' and r.return_to_zero_on_exit and args == (True,))
                if target is None:
                    break
                buffer.clear()
                transition, settled, phase = (op, ident), None, Health.BRAKING
                end_ns = time.monotonic_ns() + int(r.return_zero_timeout_s * 1e9)
            elif op == 'reserve':
                reservation = buffer.reserve(time.monotonic_ns(), *args)
                pipe.send((ident, (reservation, target.copy(), measured.copy())))
            elif op == 'submit':
                if cockpit:
                    buffer.max_steps = cockpit[0].value
                reservation, actions, limit = args
                accepted = (False if feedback_stale or cockpit and cockpit[1].value else
                            buffer.install(reservation, actions, target, velocity, next_tick=next_control_tick, limit=limit))
                with lock:
                    state['remaining'], state['resync'] = len(buffer.points), buffer.resync
                plan += int(accepted)
                pipe.send((ident, accepted))
            else:
                raise ValueError(f'Unknown robot command {op}')
    except BaseException as exc:
        reason = f'{type(exc).__name__}: {exc}'
    finally:
        try:
            if backend is not None:
                backend.stop()
        except Exception as exc:
            reason += f' SDK stop failed: {exc}'
        with lock:
            state['health'] = Health.FAULT if reason else Health.STOPPED
            state['reason'] = reason.encode()[:511]
        pipe.close()
        memory.close()


@contextmanager
def protected_cleanup():
    previous = signal.getsignal(signal.SIGINT)
    # The cockpit handler only sets an exit flag, so it also works during parking.
    if getattr(previous, 'flag_only', False):
        yield
        return
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)


class RobotProcess:
    def __init__(self, config, *, dry_run=False, backend_factory=None, leader_factory=None, cockpit=False):
        self.config = config
        self.cockpit = cockpit
        ctx = mp.get_context('spawn')
        self.lock = ctx.Lock()
        self.memory = SharedMemory(create=True, size=_STATE.itemsize)
        self.state = np.ndarray((), dtype=_STATE, buffer=self.memory.buf)
        self.state[...] = np.zeros((), dtype=_STATE)
        self.pipe, child = ctx.Pipe()
        self.events = ctx.Queue(maxsize=0 if config.dagger.enabled else 1024)
        self.error_pipe = self.failure = None
        self.sequence = 0
        backend = backend_factory or (SimulatedBackend if config.robot.simulated else SDKBackend)
        target = _control
        args = (config, dry_run, backend, child, self.memory.name, self.lock, self.events)
        if config.dagger.enabled:
            from .dual_control import dual_control
            target = dual_control
            leader = leader_factory or (SimulatedLeaderBackend if config.dagger.leader_simulated else SDKLeaderBackend)
            self.error_pipe, error_writer = ctx.Pipe(duplex=False)
            args = (config, dry_run, backend, leader, *args[3:], error_writer)
        if cockpit:
            self.episode_limit = ctx.Value('i', config.session.max_steps)
            self.park_interrupt = ctx.Value('i', 0)
            args += ((self.episode_limit, self.park_interrupt),)
        self.process = ctx.Process(target=target, args=args, name='panthera-control')
        self.closed = False
        try:
            self.process.start()
            if self.error_pipe:
                error_writer.close()
            child.close()
            deadline = time.monotonic() + 20
            while self.snapshot()['health'] == Health.STARTING:
                if time.monotonic() > deadline:
                    raise TimeoutError('Robot startup timed out')
                time.sleep(.005)
        except BaseException:
            child.close()
            self.close()
            raise

    def snapshot(self):
        with self.lock:
            row = self.state.copy()
        if self.error_pipe and row['health'] in (Health.STOPPED, Health.FAULT) and row['reason']:
            if self.failure is None:
                self.failure = self.error_pipe.recv()
            raise self.failure
        if row['health'] == Health.FAULT:
            raise RuntimeError(bytes(row['reason']).rstrip(b'\0').decode(errors='replace'))
        if row['health'] == Health.STOPPED and not self.closed:
            raise RuntimeError('Robot process stopped')
        if not self.process.is_alive() and row['health'] != Health.STOPPED:
            raise RuntimeError('Robot process exited unexpectedly')
        return {k: row[k] for k in _STATE.names}

    def _command(self, name, *args):
        self.snapshot()
        self.sequence += 1
        try:
            self.pipe.send((name, self.sequence, args))
        except (BrokenPipeError, ConnectionResetError):
            self.snapshot()  # Prefer the controller's fault reason when available.
            raise
        r = self.config.robot
        open_timeout = max(10., abs(r.gripper_open - r.gripper_closed) / max(r.gripper_velocity, .1) + 5.)
        deadline = time.monotonic() + max(r.return_zero_timeout_s, open_timeout) + 5
        while time.monotonic() < deadline:
            if self.pipe.poll(.02):
                try:
                    ident, result = self.pipe.recv()
                except EOFError:
                    self.snapshot()
                    raise RuntimeError('Robot command pipe closed')
                if ident == self.sequence:
                    return result
            self.snapshot()
        raise TimeoutError(f'Robot command timed out: {name}')

    def drain_events(self):
        while True:
            try:
                yield self.events.get_nowait()
            except queue.Empty:
                return

    def begin_episode(self, mode):
        return self._command('begin_episode', mode)

    def set_mode(self, event):
        return self._command('set_mode', event)

    def reserve(self, duration):
        return self._command('reserve', duration)

    def submit(self, reservation, actions, limit=None):
        return self._command('submit', reservation, actions, limit)

    def hold(self):
        """Discard pending motion, brake to rest and reset the episode cursor."""
        with protected_cleanup():
            return self._command('hold')

    def home(self):
        with protected_cleanup():
            count = self._command('home')
            if self.cockpit:
                return count

    def open_gripper(self):
        return self._command('open_gripper')

    def close(self, *, return_to_zero=None):
        if return_to_zero is None:
            return_to_zero = not self.cockpit
        if self.closed:
            return
        self.closed = True
        # close() is also called from finally/ExitStack and during failed startup.
        # Preserve the active failure and avoid homing with a compromised session.
        original = sys.exc_info()[1]
        normal_close = original is None or isinstance(original, KeyboardInterrupt)
        home_allowed = return_to_zero and normal_close
        try:
            with protected_cleanup():
                self._shutdown(home_allowed, normal_close, check_health=original is None)
        except Exception:
            if original is None:
                raise
            logging.exception('Robot cleanup failed while handling %r', original)

    def _shutdown(self, home_allowed, normal_close, check_health):
        with ExitStack() as resources:
            def unlink():
                with suppress(FileNotFoundError):
                    self.memory.unlink()

            resources.callback(unlink)
            resources.callback(self.memory.close)
            if self.error_pipe:
                resources.callback(self.error_pipe.close)
            resources.callback(self.pipe.close)
            resources.callback(self.events.close)
            if self.process.pid and self.process.is_alive():
                try:
                    park_leader = home_allowed if self.cockpit else normal_close
                    args = (home_allowed, park_leader) if self.config.dagger.enabled else (home_allowed,)
                    self.pipe.send(('close', 0, args))
                except (BrokenPipeError, OSError):
                    pass
                # A first SIGINT may have interrupted a reserve response larger
                # than the pipe buffer. Drain replies while the child homes.
                deadline = time.monotonic() + self.config.robot.return_zero_timeout_s + 6
                while self.process.is_alive() and time.monotonic() < deadline:
                    if self.error_pipe:
                        for _ in self.drain_events():
                            pass
                    if self.pipe.poll(.05):
                        try:
                            self.pipe.recv()
                        except EOFError:
                            break
                self.process.join(max(0, deadline - time.monotonic()))
                if self.process.is_alive():
                    self.process.terminate()
                    self.process.join()
                    raise TimeoutError('Robot process did not complete shutdown')
            if self.process.pid and check_health:
                self.snapshot()
