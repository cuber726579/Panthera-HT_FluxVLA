"""Single phase-locked servo clock, RPC dispatch and fault boundary."""
import logging
import queue
import signal
import time

from deploy.core.trajectory import JointTrackingError
from .controller import ArmController
from .dual_arm import DualArmController
from .ipc import Health, SharedStateBuffer
from .single_arm import SingleArmController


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


class ControlLoop:
    def __init__(self, controller: ArmController, shared, pipe, events):
        self.controller, self.shared = controller, shared
        self.pipe, self.events = pipe, events
        self.transition = self.deferred = None
        self.hardware_call = False
        self.period = round(1e9 / controller.control_hz)
        self.sub_period = round(1e9 / controller.servo_hz)
        self.divisor = controller.servo_hz // controller.control_hz

    def run(self):
        self.hardware_call = True
        self.controller.start()
        self.hardware_call = False
        tick = major = next_control = time.monotonic_ns()
        index = 0
        while True:
            now = time.monotonic_ns()
            if now >= tick:
                if self._tick(now, index, next_control):
                    return
                done_ns = time.monotonic_ns()
                if self.controller.q is not None:
                    tick, major, index, next_control = _advance_tick(
                        done_ns, major, index, self.divisor, self.period)
                else:
                    # Keep index=0 until the first valid feedback anchors the control grid.
                    major = done_ns + self.sub_period
                    tick = next_control = major
                    index = 0
            wait = max(0, (tick - time.monotonic_ns()) / 1e9)
            if self.transition and self.transition[0] == 'close':
                time.sleep(wait)
                continue
            if self.pipe.poll(wait) and self._rpc(next_control):
                return

    def _tick(self, now, index, next_control):
        ctrl = self.controller
        major = index == 0
        self.hardware_call = True
        ok = ctrl.poll_feedback(major)
        self.hardware_call = False
        if not ok:
            # Keep the SDK alive and refresh hold commands even during feedback loss.
            if ctrl.q is not None:
                self.hardware_call = True
                ctrl.on_stale_feedback(major)
                self.hardware_call = False
                self.shared.write(ctrl.status())
            return
        if major:
            if self.deferred:
                op, ident, args = self.deferred
                ctrl.handle_rpc(op, args, now, next_control)
            event = ctrl.step_control(now)
        self.hardware_call = True
        ctrl.step_servo(index, self.divisor)
        self.hardware_call = False
        if not major:
            return
        if event is not None:
            try:
                self.events.put_nowait(event)
            except queue.Full:  # Only best-effort rollout queues are bounded.
                pass
        finished = ctrl.finish_tick(now)
        self.shared.write(ctrl.snapshot(now))
        if self.deferred:
            self.pipe.send((self.deferred[1], None))
            self.deferred = None
        if finished:
            op, ident = self.transition
            if op == 'close':
                return True
            self.pipe.send((ident, ctrl.transition_result))
            self.transition = None

    def _rpc(self, next_control):
        try:
            op, ident, args = self.pipe.recv()
        except EOFError:
            op, ident, args = 'close', None, (False, False)
        ctrl = self.controller
        if op in ('begin_episode', 'set_mode'):
            # Apply state changes and acknowledge them only on the control grid.
            self.deferred = op, ident, args
            return
        if op == 'close' and ctrl.q is None:
            return True
        if op == 'reserve' and self.deferred is not None:
            self.pipe.send((ident, None))
            return
        result = ctrl.handle_rpc(op, args, time.monotonic_ns(), next_control)
        if op in ('open_gripper', 'home', 'hold', 'close'):
            self.transition, self.deferred = (op, ident), None
        else:
            self.shared.write(ctrl.status())
            self.pipe.send((ident, result))


def run_control(config, dry_run, adapter, factory, leader_factory, pipe, name, lock, events, errors):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    r, d = config.robot, config.dagger
    spec = adapter.spec(r)
    shared = SharedStateBuffer(spec, lock, name)
    follower = leader = controller = loop = failure = None
    hardware_call = False
    try:
        limits = adapter.load_limits(r, d)
        if d.enabled or factory is None:
            adapter.preflight(r, d)
        if factory is None:
            follower = adapter.create_follower(r, dry_run)
        else:
            custom = getattr(adapter, 'create_custom_follower', None)
            follower = custom(factory, r, dry_run) if custom else factory(r, dry_run)
        if d.enabled:
            leader = leader_factory(config, dry_run) if leader_factory else adapter.create_leader(r, d, dry_run)
            controller = DualArmController(config, limits, follower, leader, dry_run, spec)
        else:
            controller = SingleArmController(config, limits, follower, dry_run, spec)
        loop = ControlLoop(controller, shared, pipe, events)
        loop.run()
    except BaseException as exc:
        failure = exc
        hardware_call = loop.hardware_call if loop is not None else False
    finally:
        # Also stop partially constructed hardware if the second factory failed.
        for resource in ([controller] if controller else [follower, leader]):
            if resource is not None:
                try:
                    resource.stop()
                except Exception as exc:
                    logging.exception('Controller stop failed')
                    hardware_call = True
                    if failure is None:
                        failure = exc
        if failure is not None:
            events.cancel_join_thread()
        reason = f'{type(failure).__name__}: {failure}' if failure is not None else ''
        fault = failure is not None and (
            not d.enabled or hardware_call or isinstance(failure, JointTrackingError))
        shared.write(dict(health=Health.FAULT if fault else Health.STOPPED, reason=reason.encode()[:511]))
        try:
            if failure is not None:
                try:
                    errors.send(failure)
                except Exception:
                    errors.send(RuntimeError(repr(failure)))
        finally:
            errors.close()
            pipe.close()
            shared.close()
