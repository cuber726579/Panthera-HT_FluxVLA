#!/usr/bin/env python3
"""Replay saved predictions through the real buffer installer, without hardware.

No SDK, camera or model is instantiated. Predictions and their installation
versions are frozen from the log; this is not a counterfactual closed-loop run.
"""
import argparse
import hashlib
import json
from dataclasses import asdict, fields
from pathlib import Path
import sys
import time

import numpy as np
import yaml

if not __package__:  # Allow running this file directly from outside the repository.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from deploy.core.config import RobotConfig
from deploy.tools.metadata import EpisodeMetadata
from deploy.core.trajectory import JointMapping, Reservation, SafetyProjector, TrajectoryBuffer


def _robot_from_params(robot):
    if 'motion' in robot or 'homing' in robot or 'gripper' in robot or 'calibration' in robot:
        return RobotConfig(**{k: v for k, v in robot.items() if k in {f.name for f in fields(RobotConfig)}})
    # Legacy flat parameters.json compatibility for historical rollouts.
    motion = {k: robot[k] for k in ('command_velocity', 'command_acceleration', 'action_smoothing',
                                    'max_joint_step', 'max_target_jump', 'max_tracking_error') if k in robot}
    homing = {k: robot[old] for k, old in (('on_exit', 'return_to_zero_on_exit'), ('velocity', 'return_zero_velocity'),
                                           ('timeout_s', 'return_zero_timeout_s'), ('tolerance', 'return_zero_tolerance'))
              if old in robot}
    gripper = {k: robot[old] for k, old in (('closed', 'gripper_closed'), ('open', 'gripper_open'),
                                            ('open_on_start', 'open_gripper_on_start'), ('max_step', 'max_gripper_step'))
               if old in robot}
    cal = {k: robot[k] for k in ('joint_signs', 'joint_offsets') if k in robot}
    extra = robot.get('extra', {}) if isinstance(robot.get('extra'), dict) else {}
    driver = {**extra, **{k: robot[k] for k in ('sdk_root', 'robot_config', 'motor_timeout_ms',
                                                'max_torque', 'gripper_torque', 'gripper_velocity') if k in robot}}
    top = {k: robot[k] for k in ('type', 'simulated', 'control_hz', 'control_mode', 'servo_hz',
                                 'feedback_timeout_s', 'mit') if k in robot}
    return RobotConfig(**top, motion=motion, homing=homing, gripper=gripper, calibration=cal, driver=driver)


def replay(run_dir, acceleration, mode, robot_config=None):
    params = json.loads((run_dir / 'parameters.json').read_text())
    robot = params.get('robot', params)
    args = _robot_from_params(robot)
    schema = EpisodeMetadata.parse(params)
    args.control_hz = schema.fps
    dims = schema.arm_dof, schema.gripper_dof
    cal_dict = robot.get('calibration', robot)
    if 'joint_signs' not in cal_dict:
        args.calibration.joint_signs = [1.] * schema.arm_dof
    if 'joint_offsets' not in cal_dict:
        args.calibration.joint_offsets = [0.] * schema.arm_dof
    original_mode = robot.get('motion', robot).get('action_smoothing', 'none')
    args.motion.action_smoothing, args.motion.command_acceleration = mode, acceleration
    limits = params.get('joint_limits', robot.get('joint_limits'))
    if robot_config or not limits:
        limits = yaml.safe_load(Path(robot_config or args.driver['robot_config']).read_text())['robot']['joint_limits']
    n = schema.arm_dof
    safety = SafetyProjector(args, limits['lower'][:n], limits['upper'][:n], *dims)
    mapping = JointMapping(args, *dims)
    rows = [json.loads(line) for line in (run_dir / 'rollout.jsonl').read_text().splitlines()]
    predictions = [r for r in rows if r['event'] == 'prediction' and r['accepted']]
    commands = [r for r in rows if r['event'] == 'command']
    if not commands or not predictions:
        raise ValueError(f'No replayable actions in {run_dir}')
    requests = {r['chunk']: r for r in rows if r['event'] == 'inference_request'}
    if 'action_source' in commands[0]:
        return replay_dual(commands, predictions, safety, mapping, args, mode, acceleration)
    modern = 'sent_sdk' in commands[0]
    if modern:
        for row in commands:
            row.update(sent=mapping.to_policy(row['sent_sdk']), measured=mapping.to_policy(row['measured_sdk']))
        # The first command issued under each plan follows the retained prefix.
        from bisect import bisect_left
        timestamps = [r['host_monotonic_ns'] for r in commands]
        for pred in predictions:
            boundary = pred['boundary_ns']
            pred['boundary'] = (bisect_left(timestamps, boundary) if boundary is not None else
                                requests[pred['chunk']]['cursor'])
            pred['origin'] = pred['boundary'] - pred['prefix_len']
        initial = np.array(requests[predictions[0]['chunk']]['target_sdk'])
    else:
        initial = mapping.to_sdk(predictions[0]['state'])
    now = 0
    buffer = TrajectoryBuffer(safety, mapping, params.get('session', params)['max_steps'],
                              len(predictions[0]['actions']), clock=lambda: now)
    q, v = initial.copy(), np.zeros(mapping.arm_dof)
    sent, velocities, raw, times = [], [], [], []
    checked_prefix_steps = installed = 0
    requested = []
    for command in commands:
        if command['step'] != buffer.cursor:
            raise ValueError('Non-contiguous command log')
        now = buffer.cursor * buffer.period_ns
        while installed < command['plan_version']:
            prediction = predictions[installed]
            keep = prediction['boundary'] - buffer.cursor
            if not 0 <= keep <= len(buffer.points):
                raise ValueError('Invalid recorded reservation boundary')
            prefix = prediction['boundary'] - prediction['origin']
            boundary = now + keep * buffer.period_ns
            reservation = Reservation(buffer.version, boundary - prefix*buffer.period_ns,
                                      boundary, prefix, np.empty((0, mapping.total_dof)))
            before = list(buffer.points)[:keep]
            start = time.perf_counter()
            if not buffer.install(reservation, prediction['actions'], q, v, next_tick=now):
                raise AssertionError('Recorded accepted prediction was rejected')
            times.append(time.perf_counter() - start)
            for old, new in zip(before, buffer.points):
                np.testing.assert_array_equal(old[1], new[1])
                np.testing.assert_array_equal(old[2], new[2])
            checked_prefix_steps += keep
            requested = requested[:keep] + prediction['actions'][prefix:]
            installed += 1
        action = requested.pop(0)
        if 'requested' in command:
            np.testing.assert_allclose(action, command['requested'], atol=1e-12, rtol=0)
        q, v = buffer.step(now, q, v, q)
        if 'requested_sdk' in command:
            np.testing.assert_allclose(buffer.requested_sdk, command['requested_sdk'], atol=1e-12, rtol=0)
        sent.append(mapping.to_policy(q))
        velocities.append(v)
        raw.append(action)
    brake = []
    while max(abs(v)) > 1e-10:
        next_q, next_v = safety.brake(q, v)
        safety.validate(next_q, next_v, q, v, q)
        q, v = next_q, next_v
        brake.append(dict(position_sdk=q.tolist(), velocity_sdk=v.tolist()))
    sent, velocities, raw = map(np.asarray, (sent, velocities, raw))
    original = np.array([r['sent'] for r in commands])
    measured = np.array([r['measured'] for r in commands])
    if mode == original_mode and not modern:
        np.testing.assert_allclose(sent, original, atol=1e-9, rtol=0)
    accelerations = np.diff(np.vstack((np.zeros(mapping.arm_dof), velocities)), axis=0) * args.control_hz
    reversal = ((velocities[1:] * velocities[:-1] < 0)
                & (abs(velocities[1:]) > .05) & (abs(velocities[:-1]) > .05))
    boundary = np.array([r['step'] in {p['boundary'] for p in predictions[1:]} for r in commands])
    deviation = abs(sent[:, :mapping.arm_dof] - original[:, :mapping.arm_dof])
    historical_error = abs(sent[:, :mapping.arm_dof] - measured[:, :mapping.arm_dof])
    metrics = dict(mode=mode, acceleration_limit=acceleration, commands=len(commands),
                   installed_predictions=installed, checked_prefix_steps=checked_prefix_steps,
                   max_velocity=float(abs(velocities).max()), max_acceleration=float(abs(accelerations).max()),
                   acceleration_abs_p95=float(np.percentile(abs(accelerations), 95)),
                   abrupt_reversals_per_joint=reversal.sum(axis=0).tolist(),
                   max_boundary_delta_v=float(abs(accelerations[boundary]).max(initial=0) / args.control_hz),
                   deviation_from_original_rad=dict(mean=float(deviation.mean()), p95=float(np.percentile(deviation, 95)),
                                                    maximum=float(deviation.max())),
                   historical_feedback_difference_max=float(historical_error.max()),
                   historical_tracking_threshold_exceeding_ticks=int(np.sum(np.max(historical_error, axis=1) > args.motion.max_tracking_error)),
                   install_time_ms=dict(p95=float(np.percentile(times, 95) * 1000), maximum=float(max(times) * 1000)),
                   normal_stop_braking_ticks=len(brake))
    arrays = dict(sent=sent, original=original, measured=measured, requested=raw,
                  velocity_sdk=velocities, acceleration_sdk=accelerations,
                  initial_sdk=initial, boundary=boundary, control_hz=args.control_hz)
    return metrics, arrays, brake


def replay_dual(commands, predictions, safety, mapping, args, mode, acceleration):
    """Restart at each human/braking gap. RTC prefix points retain their original plan and index."""
    sent, original, measured, requested, velocities = [], [], [], [], []
    q = np.asarray(commands[0]['follower_measured_sdk'])
    v = np.zeros(mapping.arm_dof)
    for row in commands:
        if row['action_source'] != 'policy':
            q, v = np.asarray(row['applied_sdk']), np.asarray(row['velocity_sdk'])
            continue
        pred = predictions[row['policy_plan_version'] - 1]
        action = pred['actions'][row['policy_action_index']]
        raw = mapping.to_sdk(action)
        np.testing.assert_allclose(raw, row['policy_requested_sdk'], atol=1e-12, rtol=0)
        np.testing.assert_allclose(raw, row['action_sdk'], atol=1e-12, rtol=0)
        q, v = safety.project(raw, q, v)
        sent.append(mapping.to_policy(q))
        original.append(mapping.to_policy(row['applied_sdk']))
        measured.append(mapping.to_policy(row['follower_measured_sdk']))
        requested.append(action)
        velocities.append(v)
    arrays = dict(sent=sent, original=original, measured=measured, requested=requested, velocity_sdk=velocities)
    metrics = dict(mode=mode, acceleration_limit=acceleration, commands=len(sent),
                   installed_predictions=len(predictions), checked_requested=len(requested))
    return metrics, arrays, []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path, nargs='+')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--acceleration', type=float, default=1.5)
    parser.add_argument('--robot-config', type=Path, help='SDK YAML when the historical path has moved')
    args = parser.parse_args()
    if not np.isfinite(args.acceleration) or args.acceleration <= 0:
        parser.error('acceleration must be positive and finite')
    args.output.mkdir(parents=True, exist_ok=True)
    result = dict(validation='Fixed logged predictions; ideal feedback; no SDK/cameras/model opened. '
                             'Historical feedback differences are not new tracking measurements.', runs=[])
    for run in args.runs:
        entry = dict(run=str(run.resolve()), input_sha256={})
        params = json.loads((run / 'parameters.json').read_text())
        entry.update(asdict(EpisodeMetadata.parse(params)))
        robot = params.get('robot', params)
        files = [('parameters.json', run / 'parameters.json'),
                 ('rollout.jsonl', run / 'rollout.jsonl')]
        if args.robot_config or not (params.get('joint_limits') or robot.get('joint_limits')):
            robot_cfg_path = (robot.get('driver', {}).get('robot_config')
                              or robot.get('robot_config') or robot.get('extra', {})['robot_config'])
            files.append(('robot_config', args.robot_config or Path(robot_cfg_path)))
        for name, path in files:
            entry['input_sha256'][name] = hashlib.sha256(path.read_bytes()).hexdigest()
        for mode in ('none', 'acceleration'):
            metrics, arrays, brake = replay(run, args.acceleration, mode, args.robot_config)
            entry[mode] = metrics
            np.savez_compressed(args.output / f'{run.name}_{mode}.npz', **arrays)
            (args.output / f'{run.name}_{mode}_brake.json').write_text(json.dumps(brake, indent=2))
        result['runs'].append(entry)
    (args.output / 'summary.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
