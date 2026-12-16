"""Single-arm policy, braking and homing state machine."""
import numpy as np

from deploy.core.trajectory import acceleration_step
from deploy.core.types import COMMAND, ControlHealth as Health
from .controller import FollowerControl


class SingleArmController(FollowerControl):
    transition_result = None

    def __init__(self, config, limits, follower=None, dry_run=False, spec=None):
        super().__init__(config, limits, follower, dry_run, spec)
        self.servo_hz = self.r.servo_hz if self.mit_all else self.control_hz
        self.needs_substep_feedback = self.mit_all

    @property
    def step(self):
        return self.buffer.cursor

    def poll_feedback(self, is_control_tick):
        self.read_follower()
        if self.measured is None:
            return False
        arm = self.measured[:self.n]
        if np.any(arm < self.policy.lower) or np.any(arm > self.policy.upper):
            raise ValueError('Measured joints outside hard limits')
        if self.stale:
            self.buffer.clear()
            self.q, self.v = self.measured.copy(), np.zeros(self.n)
            self.stale, self.reason = False, ''
        return self.q is not None or is_control_tick

    def on_stale_feedback(self, is_control_tick):
        if not self.stale:
            self.stale, self.reason = True, 'feedback_stale'
            self.buffer.clear()
            self.interpolation = None
        if self.mit_all:
            self.follower.send_mit(self.q, self.zero, self.mit)
        else:
            self.send_position(self.q, self.zero[:self.n], False)

    def step_control(self, now):
        if self.q is None:
            self.q, self.health = self.measured.copy(), Health.READY
        self.prev_q = self.q
        feedback = self.q if self.dry_run else self.measured
        cursor = self.step
        if self.transition is None:
            self.q, self.v = self.buffer.step(now, self.q, self.v, feedback)
        else:
            self._transition_step(now, feedback)
        if self.step != cursor:
            return dict(event=COMMAND, step=cursor, plan_version=self.plan, host_monotonic_ns=now,
                        requested_sdk=self.buffer.requested_sdk.tolist(), sent_sdk=self.q.tolist(),
                        measured_sdk=self.measured.tolist(), velocity_sdk=self.v.tolist())

    def _transition_step(self, now, feedback):
        r = self.r
        if now >= self.deadline:
            raise TimeoutError('Open gripper timed out' if self.transition == 'open_gripper'
                               else 'Return to zero timed out')
        if self.health == Health.HOMING:
            q = self.q.copy()
            m = r.motion
            q[:self.n], v = acceleration_step(
                np.zeros(self.n), self.q[:self.n], self.v, dt=1/r.control_hz,
                max_velocity=min(m.command_velocity, r.homing.velocity, m.max_joint_step*r.control_hz),
                acceleration=m.command_acceleration, lower=self.policy.lower, upper=self.policy.upper)
        else:
            q, v = self.policy.brake(self.q, self.v)
            if self.transition == 'open_gripper':
                self.open_gripper(q)
            elif self.home_follower and not v.any():
                self.health = Health.HOMING
        self.policy.validate(q, v, self.q, self.v, feedback)
        self.q, self.v = q, v

    def step_servo(self, sub_index, divisor):
        self.send_reference(sub_index, divisor)

    def finish_tick(self, now):
        if not self.transition:
            return False
        if self.transition == 'open_gripper':
            finished = self.opened()
        elif self.home_follower:
            done = (self.health == Health.HOMING and max(abs(self.q[:self.n])) < 1e-9
                    and max(abs(self.v)) < 1e-9 and
                    (self.dry_run or max(abs(self.measured[:self.n])) <= self.r.homing.tolerance))
            finished = self.at_rest(now, done)
        else:
            finished = not self.v.any()
        if finished:
            self.buffer.cursor = self.plan = 0
            if self.transition != 'close':
                self.health = Health.READY
            self.transition = None
        return finished

    def handle_rpc(self, op, args, now, next_tick):
        if op in ('close', 'home', 'hold', 'open_gripper'):
            if op == 'open_gripper' and self.q is None:
                raise RuntimeError('Robot not initialized')
            self.transition_to(op, args, now)
            self.buffer.clear()
            self.health = Health.BRAKING
        elif op == 'reserve':
            if not self.stale:
                return self.buffer.reserve(now, *args), self.q.copy(), self.measured.copy()
        elif op == 'submit':
            reservation, actions, limit = args
            accepted = not self.stale and self.buffer.install(
                reservation, actions, self.q, self.v, next_tick=next_tick, limit=limit)
            self.plan += int(accepted)
            return accepted
        else:
            raise ValueError(f'Unknown robot command {op}')
