"""One outstanding prediction, with RTC reservations and deadline recovery."""
import time

import numpy as np

from .trajectory import DelayBudget, JointMapping
from .types import INFERENCE_REQUEST, PREDICTION


def _rtc_request(trajectory, actions, prefix):
    if not prefix or trajectory.rtc_method == 'none':
        return None
    return dict(actions=actions, prefix_len=prefix, config=dict(
        method=trajectory.rtc_method, use_vjp=trajectory.rtc_use_vjp,
        decay_end=min(len(actions), prefix + trajectory.rtc_decay_steps),
        max_guidance_weight=trajectory.rtc_guidance_weight))


class InferenceScheduler:
    def __init__(self, config, budget=None, clock=time):
        self.config, self.clock = config, clock
        spec, t = config.spec, config.trajectory
        self.mapping = JointMapping(config.robot, spec.arm_dof, spec.gripper_dof)
        self.budget = budget or DelayBudget(config.robot.control_hz, t.rtc_initial_delay_s, t.rtc_margin_steps,
                                            t.rtc_delay_steps, horizon=t.horizon)
        self.reset()

    def reset(self):
        self.pending = None
        self.chunk = self.due = self.prefill_age = 0
        self.last_recovery_ns = -1

    def cancel(self, client):
        if self.pending is not None:
            client.cancel_pending()
            self.pending = None
        self.prefill_age = 0

    def warmup(self, client):
        config, t = self.config, self.config.trajectory
        dummy = {key: np.zeros((c.height, c.width, 3), np.uint8) for key, c in config.cameras.streams.items()}
        dummy.update(qpos=np.zeros(self.mapping.total_dof, np.float32), task_description=config.session.instruction)
        rtc = _rtc_request(t, np.tile(dummy['qpos'], (t.horizon, 1)), self.budget.steps())
        samples = client.warmup(dummy, config.policy.warmup_runs, rtc=rtc, prefill_interval=t.prefill_interval)
        if client.action_horizon != t.horizon:
            raise ValueError(f'Configured action horizon {t.horizon}, policy returned {client.action_horizon}')
        for sample in samples:
            self.budget.observe(sample)

    def tick(self, status, cameras, robot, client, recorder, hook):
        trajectory, session = self.config.trajectory, self.config.session
        asynchronous = trajectory.inference_mode == 'async'
        idle_sleep_s = min(.005, .25 / self.config.robot.control_hz)
        cursor, remaining = int(status['cursor']), int(status['remaining'])
        if self.pending is not None:
            reservation, start, request_id, reuse_prefill = self.pending
            poll_timeout_s = idle_sleep_s
            if reservation.boundary_ns is not None:
                rem_s = max(0.0, (reservation.boundary_ns - self.clock.monotonic_ns()) * 1e-9)
                poll_timeout_s = min(idle_sleep_s, rem_s)
            try:
                reply = client.poll(poll_timeout_s)
            except TimeoutError:
                hook.on_policy_timeout(robot)
                recorder.event(event=PREDICTION, chunk=self.chunk, request_id=request_id,
                               accepted=False, discard_reason='policy_timeout', reuse_prefill=reuse_prefill)
                self.budget.observe(self.clock.monotonic() - start)
                self.prefill_age = 0
                self.pending = None
                self.due = cursor
                self.chunk += 1
                return
            if (reply is None and reservation.boundary_ns is not None
                    and self.clock.monotonic_ns() >= reservation.boundary_ns):
                # The remote REP worker may still be busy. Queue the recovery on a new socket.
                client.cancel_pending()
                self.prefill_age = 0
                self.budget.observe(self.clock.monotonic() - start)
                recorder.event(event=PREDICTION, chunk=self.chunk, request_id=request_id, accepted=False,
                               prefix_len=reservation.prefix_len, discard_reason='deadline', reuse_prefill=reuse_prefill)
                self.chunk += 1
                self.last_recovery_ns = self.clock.monotonic_ns()
                self.pending = None
                return
            if reply is not None:
                if reply['request_id'] != request_id:
                    raise RuntimeError('Unexpected policy request ID')
                accepted = robot.submit(reservation, reply['actions'],
                                        None if asynchronous else trajectory.execute_steps)
                elapsed = self.clock.monotonic() - start
                self.budget.observe(elapsed)
                recorder.event(event=PREDICTION, chunk=self.chunk, request_id=request_id, accepted=accepted,
                               reuse_prefill=reuse_prefill,
                               prefix_len=reservation.prefix_len, origin_ns=reservation.origin_ns,
                               boundary_ns=reservation.boundary_ns, end_to_end_s=elapsed,
                               rtc_method=reply['rtc_method'], actions=reply['actions'].tolist())
                self.chunk += 1
                # A late result leaves the control loop braking. Request recovery immediately.
                if not accepted:
                    self.due = cursor
                    self.prefill_age = 0
                self.pending = None
                return
            if poll_timeout_s > 0:
                return
        elif remaining < session.max_steps - cursor:
            ready = (not remaining or asynchronous and
                     (cursor >= self.due or remaining <= self.budget.steps() + 1))
            # A zero-prefix recovery can rebase only after braking has settled.
            # This also keeps the read-only and simulated trajectories consistent.
            if ready and not remaining and (np.any(status['velocity']) or status['tick_ns'] < self.last_recovery_ns):
                self.clock.sleep(.005)
                return
            if ready:
                start = self.clock.monotonic()
                obs, frames = cameras.read_latest()
                steps = self.budget.steps() if asynchronous and remaining else 0
                reserved = robot.reserve(steps / self.config.robot.control_hz)
                if reserved is None:  # Mode changed between snapshot and reservation.
                    return
                reservation, target, measured = reserved
                source = hook.select_policy_state(status, target, measured)
                obs.update(qpos=self.mapping.to_policy(source).astype(np.float32),
                           task_description=session.instruction)
                prefix = reservation.prefix_len
                rtc = _rtc_request(trajectory, reservation.rtc_actions, prefix)
                reuse_prefill = (asynchronous and prefix > 0 and 0 < self.prefill_age < trajectory.prefill_interval)
                self.prefill_age = self.prefill_age + 1 if reuse_prefill else 1
                request_id = client.submit(obs, rtc=rtc, seed=session.seed + self.chunk, reuse_prefill=reuse_prefill)
                recorder.observation(self.chunk, obs)
                recorder.event(event=INFERENCE_REQUEST, chunk=self.chunk, request_id=request_id,
                               state=obs['qpos'].tolist(), cursor=cursor, frames=frames,
                               target_sdk=target.tolist(), measured_sdk=measured.tolist(),
                               prefix_len=prefix, seed=session.seed + self.chunk, reuse_prefill=reuse_prefill)
                self.pending = reservation, start, request_id, reuse_prefill
                self.due = cursor + self.budget.trigger_after(trajectory.execute_steps)
                return
        self.clock.sleep(idle_sleep_s)
