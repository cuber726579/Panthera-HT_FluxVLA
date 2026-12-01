"""One spawned process owns all SDK calls and the monotonic servo loop."""
from contextlib import ExitStack, contextmanager, suppress
from enum import IntEnum
import glob
import logging
import multiprocessing as mp
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
import queue
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
import yaml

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
                   ('reason', 'S512')])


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


def preflight(config, sdk):
    motor_path = Path(config.robot_config).parent / sdk['param_file']
    motors = yaml.safe_load(motor_path.read_text())['robot']
    ports = sdk_serial_ports(motors)
    ids = [p['serial_id'] for b in motors['CANboard'].values() for p in b['CANport'].values()]
    if not ids or min(ids) < 1 or max(ids) > len(ports):
        raise RuntimeError(f'SDK serial IDs {ids} cannot select from {ports}')
    if not shutil.which('fuser'):
        raise RuntimeError('fuser required to check serial ownership')
    owners = subprocess.run(['fuser', *ports], capture_output=True, text=True, timeout=5)
    if owners.returncode != 1 or owners.stdout.strip() or owners.stderr.strip():
        raise RuntimeError(f'SDK serial ports busy or ownership unknown: {owners.stdout} {owners.stderr}')


class SDKBackend:
    def __init__(self, config, dry_run, sdk):
        preflight(config, sdk)
        sys.path.insert(0, str(Path(config.sdk_root) / 'panthera_python/scripts'))
        from Panthera_lib import Panthera
        self.config, self.dry_run = config, dry_run
        self.robot = Panthera(config.robot_config)
        self.last_stamps = np.zeros(7)
        self.last_updates = np.full(7, time.monotonic())

    def start(self):
        if self.robot.motor_count != 6:
            raise ValueError('Expected six arm motors')
        if not self.dry_run:
            self.robot.set_timeout(self.config.motor_timeout_ms)
            self.robot.motor_send_cmd()

    def feedback(self, last_target):
        self.robot.send_get_motor_state_cmd()
        self.robot.motor_send_cmd()
        states = self.robot.get_current_state() + [self.robot.get_current_state_gripper()]
        if len(states) != 7 or any(s.fault for s in states):
            raise RuntimeError(f'Motor fault or missing motor: {[s.fault for s in states]}')
        now = time.monotonic()
        stamps = np.asarray([s.time for s in states])
        self.last_updates[(stamps > 0) & (stamps != self.last_stamps)] = now
        self.last_stamps = stamps
        if np.any(now - self.last_updates > min(self.config.feedback_timeout_s, .5)):
            raise TimeoutError('Motor feedback stopped updating')
        if np.any(stamps <= 0):
            return None
        return vector([s.position for s in states], 7, 'motor feedback')

    def send(self, target, velocity, homing):
        if self.dry_run:
            return
        r = self.config
        if not self.robot.Joint_Pos_Vel(target[:6], velocity, r.max_torque, iswait=False):
            raise RuntimeError('SDK rejected joint command')
        if not self.robot.gripper_control(target[6], 0. if homing else r.gripper_velocity, r.gripper_torque):
            raise RuntimeError('SDK rejected gripper command')

    def stop(self):
        if not self.dry_run:
            self.robot.set_stop()


class SimulatedBackend:
    def __init__(self, config, dry_run, sdk):
        self.initial = np.r_[np.zeros(6), config.gripper_closed]

    def start(self):
        pass

    def feedback(self, last_target):
        return self.initial.copy() if last_target is None else last_target.copy()

    def send(self, target, velocity, homing):
        pass

    def stop(self):
        pass


def _control(config, dry_run, factory, pipe, name, lock, events):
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
        target, velocity = None, np.zeros(6)
        phase, transition, settled = Health.STARTING, None, None
        go_home = False
        plan = 0
        tick = time.monotonic_ns()
        while True:
            now = time.monotonic_ns()
            if now >= tick:
                measured = backend.feedback(target)
                if measured is None and target is not None:
                    raise RuntimeError('Lost initialized feedback')
                if measured is not None:
                    if np.any(measured[:6] < safety.lower) or np.any(measured[:6] > safety.upper):
                        raise ValueError('Measured joints outside hard limits')
                    if target is None:
                        target, phase = measured.copy(), Health.READY
                    # In read-only mode track a virtual actuator while still monitoring every physical motor.
                    feedback = target if dry_run else measured
                    cursor = buffer.cursor
                    if transition is None:
                        q, v = buffer.step(now, target, velocity, feedback)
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
                    backend.send(q, v, transition is not None)
                    if buffer.cursor != cursor:
                        try:
                            events.put_nowait(dict(event='command', step=cursor, plan_version=plan,
                                                   host_monotonic_ns=now, sent_sdk=q.tolist(),
                                                   measured_sdk=measured.tolist(), velocity_sdk=v.tolist()))
                        except queue.Full:
                            pass
                    target, velocity = q, v
                    done = (transition and phase == Health.HOMING and max(abs(q[:6])) < 1e-9
                            and max(abs(v)) < 1e-9 and max(abs(feedback[:6])) <= r.return_zero_tolerance)
                    settled = (settled or now) if done else None
                    held = transition is not None and not go_home and not np.any(v)
                    finished = held or (settled is not None and now - settled >= 200_000_000)
                    if finished:
                        buffer.cursor = plan = 0
                        if transition[0] != 'close':
                            phase = Health.READY
                    with lock:
                        state[()] = (measured, q, v, buffer.cursor, now, len(buffer.points), buffer.resync, phase, b'')
                    if finished:
                        op, ident = transition
                        if op == 'close':
                            break
                        pipe.send((ident, None))
                        transition, settled = None, None
                tick += buffer.period_ns
                if tick <= time.monotonic_ns():
                    tick = time.monotonic_ns() + buffer.period_ns
            if transition is not None:
                time.sleep(max(0, (tick - time.monotonic_ns()) / 1e9))
                continue
            if not pipe.poll(max(0, (tick - time.monotonic_ns()) / 1e9)):
                continue
            try:
                op, ident, args = pipe.recv()
            except EOFError:
                op, ident, args = 'close', None, ()
            if op in ('close', 'home', 'hold'):
                go_home = op == 'home' or (op == 'close' and r.return_to_zero_on_exit and args == (True,))
                if target is None:
                    break
                buffer.clear()
                transition, phase = (op, ident), Health.BRAKING
                end_ns = time.monotonic_ns() + int(r.return_zero_timeout_s * 1e9)
            elif op == 'reserve':
                reservation = buffer.reserve(time.monotonic_ns(), *args)
                pipe.send((ident, (reservation, target.copy(), measured.copy())))
            elif op == 'submit':
                reservation, actions, limit = args
                accepted = buffer.install(reservation, actions, target, velocity, next_tick=tick, limit=limit)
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
    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)


class RobotProcess:
    def __init__(self, config, *, dry_run=False, backend_factory=None):
        self.config = config
        ctx = mp.get_context('spawn')
        self.lock = ctx.Lock()
        self.memory = SharedMemory(create=True, size=_STATE.itemsize)
        self.state = np.ndarray((), dtype=_STATE, buffer=self.memory.buf)
        self.state[...] = np.zeros((), dtype=_STATE)
        self.pipe, child = ctx.Pipe()
        self.events = ctx.Queue(maxsize=1024)
        self.sequence = 0
        backend = backend_factory or (SimulatedBackend if config.robot.simulated else SDKBackend)
        self.process = ctx.Process(target=_control, args=(config, dry_run, backend, child,
                                                         self.memory.name, self.lock, self.events), name='panthera-control')
        self.closed = False
        try:
            self.process.start()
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
        deadline = time.monotonic() + self.config.robot.return_zero_timeout_s + 5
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

    def reserve(self, duration):
        return self._command('reserve', duration)

    def submit(self, reservation, actions, limit=None):
        return self._command('submit', reservation, actions, limit)

    def hold(self):
        """Discard pending motion, brake to rest and reset the episode cursor."""
        with protected_cleanup():
            self._command('hold')

    def home(self):
        with protected_cleanup():
            self._command('home')

    def close(self, *, return_to_zero=True):
        if self.closed:
            return
        self.closed = True
        # close() is also called from finally/ExitStack and during failed startup.
        # Preserve the active failure and avoid homing with a compromised session.
        original = sys.exc_info()[1]
        home_allowed = return_to_zero and (original is None or isinstance(original, KeyboardInterrupt))
        try:
            with protected_cleanup():
                self._shutdown(home_allowed, check_health=original is None)
        except Exception:
            if original is None:
                raise
            logging.exception('Robot cleanup failed while handling %r', original)

    def _shutdown(self, home_allowed, check_health):
        with ExitStack() as resources:
            def unlink():
                with suppress(FileNotFoundError):
                    self.memory.unlink()

            resources.callback(unlink)
            resources.callback(self.memory.close)
            resources.callback(self.pipe.close)
            resources.callback(self.events.close)
            if self.process.pid and self.process.is_alive():
                try:
                    self.pipe.send(('close', 0, (home_allowed,)))
                except (BrokenPipeError, OSError):
                    pass
                # A first SIGINT may have interrupted a reserve response larger
                # than the pipe buffer. Drain replies while the child homes.
                deadline = time.monotonic() + self.config.robot.return_zero_timeout_s + 6
                while self.process.is_alive() and time.monotonic() < deadline:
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
