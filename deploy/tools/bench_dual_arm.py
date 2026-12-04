"""Measure both serial links in one process. Run manually after verifying the arm identities."""
import argparse
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
import sys
import time

import numpy as np
import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from deploy.panthera.config import DEFAULT_CONFIG, DeployConfig, motor_parameters
from deploy.panthera.leader import SDKLeaderBackend
from deploy.panthera.robot import SDKBackend, preflight_dual, sdk_serial_ports, usb_identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT_CONFIG.with_name('openpi_panthera_15000_dagger.yaml'))
    parser.add_argument('--duration', type=float, default=5)
    parser.add_argument('--leader-gravity-comp', action='store_true')
    args = parser.parse_args()
    if not 0 < args.duration <= 60:
        parser.error('duration must be in (0, 60] seconds')
    cfg = DeployConfig.load(args.config)
    if not cfg.dagger.enabled or cfg.robot.simulated or cfg.dagger.leader_simulated:
        parser.error('benchmark requires dual hardware configuration')
    cfg.dagger = replace(cfg.dagger, leader_active_in_dry_run=args.leader_gravity_comp)
    follower, leader = [yaml.safe_load(Path(p).read_text())['robot'] for p in
                        (cfg.robot.robot_config, cfg.dagger.leader_config)]
    ports = sdk_serial_ports(motor_parameters(cfg.robot.robot_config, follower))
    for port in sorted(Path('/dev').glob('ttyACM*')):
        index = ports.index(str(port))+1 if str(port) in ports else None
        print(port, 'serial_id', index, usb_identity(port))
    preflight_dual(cfg, follower, leader)
    timings = {k: [] for k in ('follower_feedback', 'follower_gravity', 'leader_feedback', 'leader_gravity', 'cycle')}
    with ExitStack() as stack:
        f = SDKBackend(cfg.robot, True, follower, prechecked=True)
        stack.callback(f.stop)
        l = SDKLeaderBackend(cfg, True)
        stack.callback(l.stop)
        f.start()
        if args.leader_gravity_comp:
            l.start()
        end = time.monotonic() + args.duration
        while time.monotonic() < end:
            start = previous = time.perf_counter()
            for key, call in [('follower_feedback', lambda: f.feedback(None)), ('follower_gravity', f.robot.get_Gravity),
                              ('leader_feedback', l.feedback), ('leader_gravity', l.robot.get_Gravity)]:
                result = call()
                now = time.perf_counter()
                timings[key].append(now - previous)
                previous = now
                if key == 'leader_feedback':
                    feedback = result
            if args.leader_gravity_comp and feedback is not None:
                l.send_gravity_comp(feedback[1])
            timings['cycle'].append(time.perf_counter() - start)
            time.sleep(min(max(0, end-time.monotonic()), max(0, 1/cfg.dagger.servo_hz - timings['cycle'][-1])))
    for key, samples in timings.items():
        median = np.median(samples)
        jitter = np.abs(np.asarray(samples) - median)
        print(key, 'latency P50/P99 ms', np.percentile(samples, [50, 99])*1000,
              'jitter about median P50/P99 ms', np.percentile(jitter, [50, 99])*1000)
    multiple = int(.8 / np.percentile(timings['cycle'], 99) / cfg.robot.control_hz)
    print('Recommended servo_hz:', multiple * cfg.robot.control_hz if multiple else 'cannot sustain 30 Hz')


if __name__ == '__main__':
    main()
