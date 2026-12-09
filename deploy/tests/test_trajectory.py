from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np

from deploy.panthera.config import RobotConfig
from deploy.panthera.trajectory import (DelayBudget, JointMapping, SafetyProjector, TrajectoryBuffer,
                               acceleration_step, guard_target)

def arguments():
    return SimpleNamespace(joint_signs=[1, -1, 1, 1, -1, 1],
                           joint_offsets=[0, .2, 0, 0, .1, 0],
                           gripper_closed=0., gripper_open=1.6,
                           max_joint_step=.04, command_velocity=.3, control_hz=30,
                           max_target_jump=.75, max_tracking_error=.35,
                           max_gripper_step=.05, feedback_timeout_s=.05, motor_timeout_ms=500,
                           return_to_zero_on_exit=0, return_zero_velocity=.3,
                           return_zero_timeout_s=45., return_zero_tolerance=.03,
                           mode='dry-run')


class MappingAndLimits(unittest.TestCase):
    def setUp(self):
        self.args = arguments()
        self.lower, self.upper = np.full(6, -2.), np.full(6, 2.)

    def guard(self, goal, previous=None, measured=None):
        return guard_target(goal, np.zeros(7) if previous is None else previous,
                            np.zeros(7) if measured is None else measured,
                            self.args, self.lower, self.upper)

    def test_mapping_roundtrip_with_offsets_and_reversed_joints(self):
        mapping = JointMapping(self.args)
        raw = np.array([.1, .3, .4, -.2, .6, .1, .8])
        np.testing.assert_allclose(mapping.to_sdk(mapping.to_policy(raw)), raw)
        self.assertAlmostEqual(mapping.to_policy(raw)[-1], .5)

    def test_velocity_and_gripper_increment_limits(self):
        sent = self.guard(np.array([.2] * 6 + [1.6]))
        np.testing.assert_allclose(sent[:6], .01)
        self.assertAlmostEqual(sent[-1], .08)

    def test_rejects_nonfinite_wrong_width_joint_limits_and_large_jump(self):
        for goal in ([0] * 6, [np.nan] * 7, [np.inf] * 7,
                     [2.1] + [0] * 6, [.8] + [0] * 6):
            with self.subTest(goal=goal), self.assertRaises(ValueError):
                self.guard(goal)

    def test_rejects_stalled_robot_and_next_step_excess(self):
        previous = np.array([.36] + [0] * 6)
        with self.assertRaisesRegex(ValueError, 'not following'):
            self.guard(previous, previous=previous)
        previous[0] = .349
        with self.assertRaisesRegex(ValueError, 'Next command'):
            self.guard(np.array([.5] + [0] * 6), previous=previous)

    def test_calibration_validation(self):
        self.args.joint_signs[0] = 0
        with self.assertRaises(ValueError):
            JointMapping(self.args)


class Projection(unittest.TestCase):
    def step(self, target, q, v, **kw):
        options = dict(dt=1/30, max_velocity=.3, acceleration=1.5,
                       lower=np.full(6, -1.), upper=np.full(6, 1.))
        options.update(kw)
        return acceleration_step(np.full(6, target), q, v, **options)

    def test_reversal_and_constant_target_settle_without_limit_overshoot(self):
        q, v = np.zeros(6), np.zeros(6)
        for target in [1.] * 140 + [-1.] * 260 + [.1] * 180:
            new_q, new_v = self.step(target, q, v)
            self.assertLessEqual(np.max(abs(new_v-v)), .05 + 1e-10)
            self.assertLessEqual(np.max(abs(new_v)), .3 + 1e-10)
            self.assertLessEqual(np.max(abs(new_q)), 1. + 1e-10)
            np.testing.assert_allclose(new_q-q, new_v/30, atol=1e-12)
            q, v = new_q, new_v
        np.testing.assert_allclose(q, .1, atol=1e-9)
        np.testing.assert_allclose(v, 0, atol=1e-9)

    def test_retarget_inside_braking_distance_and_hard_limit_infeasibility(self):
        q, v = np.zeros(6), np.full(6, .3)
        new_q, new_v = self.step(0., q, v)
        np.testing.assert_allclose(new_v, .25)
        self.assertTrue(np.all(new_q > q))  # Cannot stop instantaneously at reference.
        with self.assertRaisesRegex(ValueError, 'feasible braking'):
            self.step(.99, np.full(6, .999), v)


class Timeline(unittest.TestCase):
    def setUp(self):
        r = replace(RobotConfig(), joint_offsets=[.123456789]*6, gripper_open=1.69)
        self.mapping = JointMapping(r)
        self.safety = SafetyProjector(r, [-2]*6, [2]*6)
        self.now = 0
        self.buffer = TrajectoryBuffer(self.safety, self.mapping, 100, clock=lambda: self.now)
        self.q, self.v = np.zeros(7), np.zeros(6)
        self.actions = np.tile([.4]*6 + [.7], (50, 1))

    def tick(self):
        self.q, self.v = self.buffer.step(self.now, self.q, self.v, self.q)
        self.now += self.buffer.period_ns

    def install(self, res):
        return self.buffer.install(res, self.actions, self.q, self.v, next_tick=self.now)

    def test_warmup_late_braking_and_recovery(self):
        budget = DelayBudget(30, initial_s=.25, warmup=[.62, .65, .67])
        self.assertEqual(budget.steps(), 23)
        self.assertLess(budget.trigger_after(40), 40)
        first = self.buffer.reserve(self.now, 0)
        self.now += 750_000_000
        self.assertTrue(self.install(first))
        for _ in range(12):
            self.tick()
        res = self.buffer.reserve(self.now, budget.steps()/30)
        expected = list(self.buffer.points)
        self.assertEqual(res.prefix_len, 23)
        np.testing.assert_allclose(self.mapping.to_policy(expected[0][1]), res.rtc_actions[0])
        for _ in range(20):
            self.tick()
        self.assertTrue(self.install(res))
        for (_, q1, v1, raw1), (_, q2, v2, raw2) in zip(expected[20:], self.buffer.points):
            np.testing.assert_array_equal(raw1, raw2)
            np.testing.assert_array_equal(q1, q2)
            np.testing.assert_array_equal(v1, v2)
        self.assertFalse(self.install(res))
        late = self.buffer.reserve(self.now, .2)
        for _ in range(late.prefix_len):
            self.tick()
        for _ in range(10):
            v = self.v.copy()
            self.tick()
            self.assertLessEqual(max(abs(self.v-v)), 1.5/30 + 1e-9)
        self.assertFalse(self.install(late))
        np.testing.assert_array_equal(self.v, 0.)
        self.assertTrue(self.buffer.resync)
        retry = self.buffer.reserve(self.now, 1.)
        self.assertEqual(retry.prefix_len, 0)
        self.assertTrue(self.install(retry))
        self.tick()
        self.assertGreater(max(abs(self.v)), 0.)

    def test_clock_overrun_discards_stale_points(self):
        res = self.buffer.reserve(0, 0.)
        self.assertTrue(self.install(res))
        self.now += self.buffer.period_ns*4
        self.tick()
        self.assertEqual(self.buffer.cursor, 0)
        self.assertTrue(self.buffer.resync)

    def test_short_queue_locked_until_actual_boundary(self):
        # 50 point horizon, 20 remaining, estimated inference latency 28 ticks.
        self.assertTrue(self.install(self.buffer.reserve(self.now, 0)))
        for _ in range(30):
            self.tick()
        points = list(self.buffer.points)
        res = self.buffer.reserve(self.now, 28/30)
        self.assertEqual(res.prefix_len, 20)
        self.assertEqual(res.boundary_ns, points[-1][0] + self.buffer.period_ns)
        np.testing.assert_array_equal(res.rtc_actions, [self.mapping.to_policy(q) for _, q, _, _ in points])
        for _, q, v, _ in points[:17]:
            self.tick()
            np.testing.assert_array_equal(self.q, q)
            np.testing.assert_array_equal(self.v, v)
        # Install before the shortened deadline, leaving three committed points.
        self.actions[:] = .1
        self.assertTrue(self.install(res))
        for _, q, v, _ in points[17:]:
            self.tick()
            np.testing.assert_array_equal(self.q, q)
            np.testing.assert_array_equal(self.v, v)
        self.assertEqual(self.now, res.boundary_ns)
        self.assertEqual(len(self.buffer.points), 30)
        self.tick()
        self.assertFalse(self.buffer.resync)

    def test_late_short_queue_runs_to_end_before_braking(self):
        self.assertTrue(self.install(self.buffer.reserve(self.now, 0)))
        for _ in range(35):
            self.tick()
        points = list(self.buffer.points)
        res = self.buffer.reserve(self.now, 28/30)
        for _, q, v, _ in points:
            self.tick()
            np.testing.assert_array_equal(self.q, q)
            np.testing.assert_array_equal(self.v, v)
        initial_v = self.v.copy()
        self.tick()
        self.assertTrue(self.buffer.resync)
        self.assertFalse(self.install(res))
        self.assertLess(max(abs(self.v)), max(abs(initial_v)))
        self.assertLessEqual(max(abs(self.v - initial_v)), 1.5/30 + 1e-9)

    def test_early_trigger_warns_once(self):
        budget = DelayBudget(30, fixed_steps=28, horizon=50)
        with self.assertLogs('deploy.panthera.trajectory', level='WARNING') as logs:
            for _ in range(3):
                self.assertEqual(budget.trigger_after(25), 21)
        self.assertEqual(len(logs.output), 1)
        self.assertIn('from 25 to 21', logs.output[0])

    def test_invalid_prediction_does_not_publish_partial_plan(self):
        res = self.buffer.reserve(0, 0)
        self.actions[4, 0] = 100
        with self.assertRaises(ValueError):
            self.install(res)
        self.assertFalse(self.buffer.points)


class SubtickScheduler(unittest.TestCase):
    def test_advance_tick_stays_phase_locked_under_subtick_jitter(self):
        from deploy.panthera.robot import _advance_tick

        period = round(1e9 / 30)
        divisor = 6
        t0 = 1_000_000_000
        major = tick = t0
        index = 0
        # Simulate 500 30 Hz cycles where sub-ticks occasionally overrun 5.55 ms (taking 7-10 ms).
        for step in range(500):
            for sub in range(divisor):
                work_ns = 8_000_000 if (step % 5 == 0 and sub == 1) else 1_000_000
                now = max(tick, t0) + work_ns
                tick, major, index, next_ctrl = _advance_tick(now, major, index, divisor, period)
                if index != 0:
                    self.assertEqual(next_ctrl, t0 + (step + 1) * period)
            self.assertEqual(index, 0)
            self.assertEqual(major, t0 + (step + 1) * period)
            self.assertEqual(tick, major)

    def test_advance_tick_skips_stale_subticks_on_major_overrun(self):
        from deploy.panthera.robot import _advance_tick

        period = round(1e9 / 30)
        t0 = 1_000_000_000
        # Sub-tick 1 finishes after next 30 Hz boundary -> skip straight to index 0 on next_major.
        tick, major, index, next_ctrl = _advance_tick(t0 + period + 2_000_000, t0, 0, 6, period)
        self.assertEqual((tick, major, index, next_ctrl), (t0 + period, t0 + period, 0, t0 + period))
