"""In-process controller contract and shared follower motion primitives."""
from typing import Protocol

import numpy as np

from deploy.core.trajectory import JointMapping, SafetyProjector, TrajectoryBuffer
from deploy.core.types import ArmState, ControlHealth as Health


def open_gripper_timeout(robot) -> float:
    grip_vel = robot.driver.get('gripper_velocity', .5) or .5
    return max(10., abs(robot.gripper.open - robot.gripper.closed) / max(grip_vel, .1) + 5.)


class ArmController(Protocol):
    q: np.ndarray | None
    transition_result: int | None
    control_hz: int
    servo_hz: int
    needs_substep_feedback: bool

    def start(self): ...
    def poll_feedback(self, is_control_tick: bool) -> bool: ...
    def on_stale_feedback(self, is_control_tick: bool): ...
    def step_control(self, now_ns: int) -> dict | None: ...
    def step_servo(self, sub_index: int, divisor: int): ...
    def handle_rpc(self, op, args, now_ns, next_tick): ...
    def finish_tick(self, now_ns: int) -> bool: ...
    def status(self) -> dict: ...
    def snapshot(self, now_ns: int) -> dict: ...
    def stop(self): ...


class FollowerControl:
    """Both controllers operate on the same committed trajectory and interpolation grid."""
    mode = reason = ''
    transition = settled = measured = interpolation = None
    stale = home_follower = False
    health = Health.STARTING
    plan = 0

    def __init__(self, config, limits, follower, dry_run, spec):
        self.r, self.limits, self.follower = config.robot, limits, follower
        self.dry_run = dry_run
        self.spec = spec or config.spec
        self.n = self.spec.arm_dof
        dims = self.n, self.spec.gripper_dof
        self.control_hz = self.r.control_hz
        self.mit = self.r.mit.to_params()
        self.mit_all = self.r.control_mode == 'mit_all'
        self.policy = SafetyProjector(self.r, limits.lower[:self.n], limits.upper[:self.n], *dims)
        self.buffer = TrajectoryBuffer(self.policy, JointMapping(self.r, *dims), config.session.max_steps,
                                       config.trajectory.horizon)
        self.q = self.prev_q = None
        self.v = np.zeros(self.n)
        self.zero = np.zeros(self.spec.total_dof)
        self.follower_v = self.tau = self.zero

    def start(self):
        self.follower.start()

    def stop(self):
        self.follower.stop()

    def read_follower(self):
        sample = self.follower.feedback(self.q)
        if isinstance(sample, ArmState):
            self.measured, self.follower_v, self.tau = sample.q, sample.v, sample.tau
        else:  # Original SDK backends expose velocity and torque separately.
            self.measured = sample
            self.follower_v = getattr(self.follower, 'v', self.zero)
            self.tau = getattr(self.follower, 'tau', self.zero)
        if self.measured is not None:
            self.last_measured = self.measured.copy()

    def send_position(self, q, v, homing):
        self.follower.send_pos_vel(q, v, homing)

    def send_reference(self, index, divisor):
        if not self.mit_all:
            if index == 0:
                self.send_position(self.q, self.v, self.transition in ('home', 'close', 'hold'))
            return
        if index == 0:
            delta = self.q - self.prev_q
            self.interpolation = self.prev_q, delta, np.r_[self.v, delta[self.n:] * self.control_hz]
        if self.interpolation is None:
            self.follower.send_mit(self.q, self.zero, self.mit)
        else:
            start, delta, velocity = self.interpolation
            self.follower.send_mit(start + delta * ((index + 1) / divisor), velocity, self.mit)

    def transition_to(self, op, args, now):
        self.transition, self.settled = op, None
        self.home_follower = op == 'home' or (op == 'close' and args[0] and self.r.homing.on_exit)
        timeout = open_gripper_timeout(self.r) if op == 'open_gripper' else self.r.homing.timeout_s
        self.deadline = now + int(timeout * 1e9)

    def open_gripper(self, q):
        g = self.r.gripper
        step = g.max_step * abs(g.open - g.closed)
        grip = self.q[self.n:]
        q[self.n:] = grip + np.clip(g.open - grip, -step, step)

    def opened(self):
        g = self.r.gripper
        tol = min(.06, .05 * abs(g.open - g.closed))
        return (not self.v.any() and np.all(abs(self.q[self.n:] - g.open) <= 1e-9)
                and (self.dry_run or np.all(abs(self.measured[self.n:] - g.open) <= tol)))

    def at_rest(self, now, done):
        if not done:
            self.settled = None
        elif self.settled is None:
            self.settled = now
        return self.settled is not None and now - self.settled >= 200_000_000

    def status(self):
        return dict(remaining=len(self.buffer.points), resync=self.buffer.resync,
                    control_mode=self.mode, hold_reason=self.reason)

    def snapshot(self, now):
        return dict(**self.status(), measured=self.measured, last_target=self.q, velocity=self.v,
                    cursor=self.buffer.cursor, tick_ns=now, health=self.health, step=self.step)
