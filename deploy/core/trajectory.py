"""SDK-space motion projection and monotonic trajectory reservations."""
from collections import deque
from dataclasses import dataclass, replace
import logging
import math
import time

import numpy as np


def braking_speed(distance, dt, acceleration, *, arm_dof=None):
    """Largest next speed whose discrete braking tail fits in distance.

    The tail includes this tick's displacement: dt * sum(max(v-i*a*dt, 0)).
    This is deliberately discrete, rather than sqrt(2*a*d), which can cross
    a limit by one tick. All calculations are in SDK joint coordinates.
    """
    distance = np.maximum(distance, 0.)
    if arm_dof is not None and distance.shape != (arm_dof,):
        raise ValueError('Invalid braking distance dimension')
    dv = acceleration * dt
    n = np.maximum(1., np.ceil((np.sqrt(1. + 8. * distance / (dv * dt)) - 1.) / 2.))
    return (distance / dt + dv * n * (n - 1.) / 2.) / n


def acceleration_step(desired, previous, velocity, *, dt, max_velocity,
                      acceleration, lower, upper, arm_dof=None):
    """Project one arm reference with braking and acceleration bounds.

    Retargeting inside the stopping distance may overshoot the *reference*;
    hard joint limits must remain reachable under braking, or we fail closed.
    Limits concern nominal command ticks, not measured motor acceleration.
    """
    desired, previous, velocity, lower, upper = [
        np.asarray(x, dtype=np.float64) for x in (desired, previous, velocity, lower, upper)]
    arm_dof = desired.size if arm_dof is None else arm_dof
    if not arm_dof or any(x.shape != (arm_dof,) or not np.isfinite(x).all()
           for x in (desired, previous, velocity, lower, upper)):
        raise ValueError('Acceleration projection requires matching finite joint values')
    if (not np.isfinite([dt, max_velocity, acceleration]).all()
            or min(dt, max_velocity, acceleration) <= 0 or np.any(lower >= upper)):
        raise ValueError('Invalid acceleration projection limits')
    eps = 1e-10
    if (np.any(previous < lower - eps) or np.any(previous > upper + eps)
            or np.any(desired < lower) or np.any(desired > upper)
            or np.any(np.abs(velocity) > max_velocity + eps)):
        raise ValueError('Acceleration projection starts outside limits')
    dv = acceleration * dt
    low = np.maximum.reduce((np.full(arm_dof, -max_velocity), velocity - dv,
                             -braking_speed(previous - lower, dt, acceleration)))
    high = np.minimum.reduce((np.full(arm_dof, max_velocity), velocity + dv,
                              braking_speed(upper - previous, dt, acceleration)))
    if np.any(low > high + eps):
        raise ValueError('No feasible braking trajectory before joint limit')
    error = desired - previous
    wanted = np.sign(error) * np.minimum(max_velocity, braking_speed(abs(error), dt, acceleration))
    projected_velocity = np.clip(wanted, low, np.maximum(low, high))
    projected = previous + projected_velocity * dt
    if np.any(projected < lower - eps) or np.any(projected > upper + eps):
        raise ValueError('Projected command outside joint limits')
    return projected, projected_velocity


def vector(value, size, name):
    value = np.asarray(value, dtype=np.float64)
    if value.shape != (size,) or not np.isfinite(value).all():
        raise ValueError(f'{name}: expected {size} finite numbers, got {value}')
    return value


class JointMapping:
    def __init__(self, args, arm_dof=6, gripper_dof=1):
        self.arm_dof, self.gripper_dof = arm_dof, gripper_dof
        self.total_dof = arm_dof + gripper_dof
        self.signs = vector(args.calibration.joint_signs, arm_dof, 'joint signs')
        self.offsets = vector(args.calibration.joint_offsets, arm_dof, 'joint offsets')
        if not np.isin(self.signs, [-1, 1]).all():
            raise ValueError('Joint signs must be -1 or +1')
        self.closed, self.open = args.gripper.closed, args.gripper.open
        if not np.isfinite([self.closed, self.open]).all() or self.closed == self.open:
            raise ValueError('Gripper endpoints must be finite and distinct')

    def to_policy(self, raw):
        raw = vector(raw, self.total_dof, 'SDK state')
        return np.r_[self.signs * (raw[:self.arm_dof] - self.offsets),
                     np.clip((raw[self.arm_dof:] - self.closed) / (self.open - self.closed), 0, 1)]

    def to_sdk(self, action):
        action = vector(action, self.total_dof, 'policy action')
        return np.r_[self.signs * action[:self.arm_dof] + self.offsets,
                     self.closed + np.clip(action[self.arm_dof:], 0, 1) * (self.open - self.closed)]


def guard_target(desired, previous, measured, args, lower, upper, arm_dof=6, gripper_dof=1):
    """Validate before sending, then bound target increments in SDK coordinates."""
    m, g = args.motion, args.gripper
    desired = vector(desired, arm_dof + gripper_dof, 'target')
    previous = vector(previous, arm_dof + gripper_dof, 'previous target')
    measured = vector(measured, arm_dof + gripper_dof, 'feedback')
    if np.any(desired[:arm_dof] < lower) or np.any(desired[:arm_dof] > upper):
        raise ValueError(f'Policy target outside SDK joint limits: {desired[:arm_dof]}')
    if np.max(np.abs(desired[:arm_dof] - previous[:arm_dof])) > m.max_target_jump:
        raise ValueError(f'Policy target jump exceeds {m.max_target_jump} rad')
    if np.max(np.abs(previous[:arm_dof] - measured[:arm_dof])) > m.max_tracking_error:
        raise ValueError('Robot is not following the previous command')
    limit = min(m.max_joint_step, m.command_velocity / args.control_hz)
    result = previous.copy()
    result[:arm_dof] += np.clip(desired[:arm_dof] - previous[:arm_dof], -limit, limit)
    if np.max(np.abs(result[:arm_dof] - measured[:arm_dof])) > m.max_tracking_error:
        raise ValueError('Next command would exceed tracking-error limit')
    grip_limit = g.max_step * abs(g.open - g.closed)
    result[arm_dof:] += np.clip(desired[arm_dof:] - previous[arm_dof:], -grip_limit, grip_limit)
    return result


def smoothing_enabled(args):
    return args.motion.action_smoothing == 'acceleration'


def project_target(desired, previous, velocity, args, lower, upper, arm_dof=6, gripper_dof=1):
    """Plan in SDK coordinates without reading or mutating live controller state."""
    m = args.motion
    # Retain raw prediction checks and the existing independent gripper limiter.
    target = guard_target(desired, previous, previous, args, lower, upper, arm_dof, gripper_dof)
    if smoothing_enabled(args):
        target[:arm_dof], next_velocity = acceleration_step(
            desired[:arm_dof], previous[:arm_dof], velocity, dt=1 / args.control_hz,
            max_velocity=min(m.command_velocity, m.max_joint_step * args.control_hz),
            acceleration=m.command_acceleration, lower=lower, upper=upper)
    else:
        dt = 1 / args.control_hz
        next_velocity = (target[:arm_dof] - previous[:arm_dof]) / dt
        next_velocity = np.clip(next_velocity,
                                -braking_speed(previous[:arm_dof] - lower, dt, m.command_acceleration),
                                braking_speed(upper - previous[:arm_dof], dt, m.command_acceleration))
        target[:arm_dof] = previous[:arm_dof] + next_velocity * dt
    return target, next_velocity


class JointTrackingError(ValueError):
    """Live joint feedback is too far from the command to continue applying torque."""


def validate_committed_target(target, velocity, previous, previous_velocity, measured,
                              args, lower, upper, arm_dof=6, gripper_dof=1):
    """Validate, never reproject, a committed SDK command against live feedback."""
    m, g = args.motion, args.gripper
    target = vector(target, arm_dof + gripper_dof, 'committed target')
    velocity = vector(velocity, arm_dof, 'committed velocity')
    eps = 1e-9
    if np.any(target[:arm_dof] < np.asarray(lower) - eps) or np.any(target[:arm_dof] > np.asarray(upper) + eps):
        raise ValueError('Committed target outside SDK joint limits')
    if not np.allclose((target[:arm_dof] - previous[:arm_dof]) * args.control_hz,
                       velocity, atol=eps, rtol=0):
        raise RuntimeError('Velocity does not match committed position trajectory')
    speed = min(m.command_velocity, m.max_joint_step * args.control_hz)
    if np.max(abs(velocity)) > speed + eps:
        raise ValueError('Committed velocity exceeds configured limit')
    if (smoothing_enabled(args)
            and np.max(abs(velocity - previous_velocity)) > m.command_acceleration / args.control_hz + eps):
        raise ValueError('Committed acceleration exceeds configured limit')
    if np.any(abs(target[arm_dof:] - previous[arm_dof:])
            > g.max_step * abs(g.open - g.closed) + eps):
        raise ValueError('Committed gripper step exceeds configured limit')
    if np.max(abs(previous[:arm_dof] - measured[:arm_dof])) > m.max_tracking_error:
        raise JointTrackingError('Robot is not following the previous command')
    if np.max(abs(target[:arm_dof] - measured[:arm_dof])) > m.max_tracking_error:
        raise JointTrackingError('Next command would exceed tracking-error limit')


class SafetyProjector:
    def __init__(self, config, lower, upper, arm_dof=6, gripper_dof=1):
        self.arm_dof, self.gripper_dof = arm_dof, gripper_dof
        self.config = config
        self.lower = vector(lower, arm_dof, 'lower')
        self.upper = vector(upper, arm_dof, 'upper')
        self.brake_config = replace(config, motion=replace(config.motion, action_smoothing='acceleration'))

    def project(self, desired, previous, velocity):
        return project_target(desired, previous, velocity, self.config, self.lower, self.upper,
                              self.arm_dof, self.gripper_dof)

    def brake(self, previous, velocity):
        return project_target(previous, previous, velocity, self.brake_config, self.lower, self.upper,
                              self.arm_dof, self.gripper_dof)

    def validate(self, target, velocity, previous, previous_velocity, measured):
        validate_committed_target(target, velocity, previous, previous_velocity, measured,
                                  self.config, self.lower, self.upper, self.arm_dof, self.gripper_dof)


class TeleopProjector:
    def __init__(self, robot, dagger, limits, arm_dof=6, gripper_dof=1):
        self.arm_dof, self.gripper_dof = arm_dof, gripper_dof
        self.dt = 1 / robot.control_hz
        self.velocity = min(dagger.teleop.velocity, robot.motion.max_joint_step * robot.control_hz)
        self.acceleration = dagger.teleop.acceleration
        # Human targets are raw radians. Also respect a tighter calibrated step.
        self.grip_step = robot.gripper.max_step * min(1., abs(robot.gripper.open - robot.gripper.closed))
        self.limits = limits

    def project(self, desired, previous, velocity):
        lo, hi = self.limits.lower, self.limits.upper
        desired = np.clip(vector(desired, self.arm_dof + self.gripper_dof, 'leader'), lo, hi)
        q, v = acceleration_step(desired[:self.arm_dof], previous[:self.arm_dof], velocity,
                                 dt=self.dt, max_velocity=self.velocity, acceleration=self.acceleration,
                                 lower=lo[:self.arm_dof], upper=hi[:self.arm_dof])
        grip = previous[self.arm_dof:] + np.clip(desired[self.arm_dof:] - previous[self.arm_dof:], -self.grip_step, self.grip_step)
        return np.r_[q, grip], v


@dataclass(frozen=True)
class Reservation:
    version: int
    origin_ns: int
    boundary_ns: int | None
    prefix_len: int
    rtc_actions: np.ndarray


class TrajectoryBuffer:
    """Single owner. Queue entries are (due_ns, projected SDK position, velocity, requested SDK position).

    An empty reservation starts on the next live tick even after a long wait.
    A timed reservation can only replace points beyond its locked prefix.
    """
    def __init__(self, projector, mapping, max_steps, horizon=50, clock=time.monotonic_ns,
                 *, arm_dof=None, gripper_dof=None):
        self.arm_dof = mapping.arm_dof if arm_dof is None else arm_dof
        self.gripper_dof = mapping.gripper_dof if gripper_dof is None else gripper_dof
        self.total_dof = self.arm_dof + self.gripper_dof
        for component in (mapping, projector):
            if (component.arm_dof, component.gripper_dof) != (self.arm_dof, self.gripper_dof):
                raise ValueError('Inconsistent trajectory dimensions')
        self.projector, self.mapping, self.clock = projector, mapping, clock
        self.period_ns = round(1e9 / projector.config.control_hz)
        self.max_steps, self.horizon = max_steps, horizon
        self.requested_sdk = None
        self.points = deque()
        self.cursor = self.version = 0
        self.resync = True

    def clear(self):
        self.points.clear()
        self.version += 1
        self.resync = True

    def reserve(self, now, prefix_duration):
        steps = round(prefix_duration * 1e9 / self.period_ns)
        if steps < 0:
            raise ValueError('Negative prefix duration')
        if self.points and (steps == 0 or self.points[0][0] + self.period_ns <= now):
            self.clear()
        self.version += 1  # Only the most recent reservation can commit.
        if not self.points:
            return Reservation(self.version, now, None, 0, np.empty((0, self.total_dof)))
        steps = min(steps, len(self.points))
        origin = self.points[0][0]
        actions = np.stack([self.mapping.to_policy(point[1]) for point in self.points])
        # The discarded suffix is guidance context only. If inference misses the
        # boundary, the control loop starts braking on that very tick.
        while len(self.points) > steps:
            self.points.pop()
        return Reservation(self.version, origin, origin + steps * self.period_ns, steps, actions)

    def install(self, reservation, actions, previous, velocity, *, next_tick, limit=None):
        """Check the deadline again after projection, before publishing any suffix."""
        if reservation.version != self.version:
            return False
        boundary = reservation.boundary_ns
        if boundary is not None and self.clock() > boundary:
            self.clear()
            return False
        actions = np.asarray(actions, dtype=np.float64)
        if actions.shape != (self.horizon, self.total_dof) or not np.isfinite(actions).all():
            raise ValueError(f'Expected {self.horizon} finite {self.total_dof}D actions')
        kept = [p for p in self.points if boundary is not None and p[0] < boundary]
        if kept:
            _, previous, velocity, _ = kept[-1]
        start = reservation.prefix_len
        count = min(len(actions) - start, self.max_steps - self.cursor - len(kept))
        if limit is not None:
            count = min(count, limit)
        suffix = []
        for raw in actions[start:start + count]:
            requested = self.mapping.to_sdk(raw)
            previous, velocity = self.projector.project(requested, previous, velocity)
            suffix.append((previous, velocity, requested))
        now = self.clock()
        if boundary is not None and now > boundary:
            self.clear()
            return False
        first = boundary if boundary is not None else next_tick
        self.points = deque(kept)
        self.points.extend((first + i * self.period_ns, *point) for i, point in enumerate(suffix))
        self.resync = False
        self.version += 1
        return True

    def step(self, now, previous, velocity, measured):
        self.requested_sdk = None
        if self.points and now >= self.points[0][0] + self.period_ns:
            # Skipping intermediate targets would violate slew limits.
            self.clear()
        if self.points and now >= self.points[0][0]:
            _, target, speed, self.requested_sdk = self.points.popleft()
            self.cursor += 1
        else:
            target, speed = self.projector.brake(previous, velocity)
            if not self.points:
                self.resync = True
        self.projector.validate(target, speed, previous, velocity, measured)
        return target, speed


class DelayBudget:
    def __init__(self, hz, initial_s=.3, margin_steps=2, fixed_steps=0, warmup=(), horizon=50):
        self.hz, self.initial_s, self.horizon = hz, initial_s, horizon
        self.margin_steps, self.fixed_steps = margin_steps, fixed_steps
        self.samples = deque(maxlen=20)
        self._warned_early = False
        for sample in warmup:
            self.observe(sample)

    def observe(self, elapsed_s):
        if not math.isfinite(elapsed_s) or elapsed_s < 0:
            raise ValueError('Invalid inference latency')
        self.samples.append(elapsed_s)

    def steps(self):
        latency = np.percentile(self.samples, 95) if self.samples else self.initial_s
        return min(self.horizon - 1, max(1, self.fixed_steps or math.ceil(latency * self.hz) + self.margin_steps))

    def trigger_after(self, execute_steps):
        prefix = self.steps()
        trigger = min(execute_steps, max(1, self.horizon - prefix - 1))
        if trigger < execute_steps and not self._warned_early:
            logging.getLogger(__name__).warning(
                'Advancing inference trigger from %d to %d steps (prefix %d, horizon %d)',
                execute_steps, trigger, prefix, self.horizon)
            self._warned_early = True
        return trigger
