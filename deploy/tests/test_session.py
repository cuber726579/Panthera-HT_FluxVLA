"""Drive two complete episodes through the real client, cameras and spawned servo."""
from contextlib import ExitStack, closing
from dataclasses import replace
import io
import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock, patch

import msgpack
import numpy as np
import pytest
import zmq

from deploy.tests.loopback import inproc_transport, server_endpoint, tcp_available
from deploy.core.config import DeployConfig
from deploy.core.policy_client import PolicyClient, _decode_array, local_endpoint
from deploy.core.runner import RolloutHook, run, run_episode
from deploy.core.scheduler import InferenceScheduler, _rtc_request
from deploy.core.trajectory import DelayBudget


class Loopback:
    def __init__(self, config, reported_checkpoint=None, on_predict=None):
        self.config = config
        self.checkpoint = reported_checkpoint or config.policy.checkpoint
        tcp = tcp_available()
        self.transport = ExitStack() if tcp else inproc_transport()
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REP)
        config.policy.endpoint = server_endpoint(self.socket, tcp)
        self.stop = threading.Event()
        self.requests = []
        self.on_predict = on_predict
        self.thread = threading.Thread(target=self.serve, daemon=True)
        self.thread.start()

    def serve(self):
        while not self.stop.is_set():
            if not self.socket.poll(50):
                continue
            request = msgpack.unpackb(self.socket.recv(), raw=False)
            if request['endpoint'] == 'get_status':
                response = dict(status='ready', model=self.config.policy.model,
                                checkpoint_dir=self.checkpoint)
            else:
                data = request['data']
                rtc = data['rtc']
                obs = msgpack.unpackb(data['obs_data'], raw=False)
                self.requests.append((obs, rtc, data['seed']))
                if self.on_predict is not None:
                    self.on_predict(rtc)
                else:
                    # Miss the first episode's second prediction, independently of warmup count.
                    late = data['seed'] == self.config.session.seed + 1
                    time.sleep(.24 if late else .01)
                actions = np.tile([.1]*6+[.7], (self.config.trajectory.horizon, 1))
                buf = io.BytesIO()
                np.save(buf, actions)
                response = dict(action_data=buf.getvalue(), infer_time=.01,
                                rtc_method=rtc['config']['method'] if rtc else 'none',
                                rtc_prefix_len=rtc['prefix_len'] if rtc else 0)
            self.socket.send(msgpack.packb(response, use_bin_type=True))

    def close(self):
        self.stop.set()
        self.thread.join()
        self.socket.close()
        self.context.term()
        self.transport.close()


def test_poll_wakes_on_loopback_reply():
    cfg = DeployConfig.load()
    ready, release = threading.Event(), threading.Event()

    def delayed_reply(_):
        ready.set()
        release.wait(2)
        time.sleep(.0015)

    with closing(Loopback(cfg, on_predict=delayed_reply)), closing(PolicyClient(cfg.policy)) as client:
        ident = client.submit({})
        assert ready.wait(2)
        start = time.monotonic()
        release.set()
        reply = client.poll(timeout_s=.05)
        elapsed = time.monotonic() - start
        assert reply['request_id'] == ident
        assert elapsed < .010, elapsed


def test_poll_rounds_up_submillisecond_wait_without_request_deadline():
    client = PolicyClient.__new__(PolicyClient)
    client.pending, client.poller, client.socket = 1, Mock(), Mock()
    client.poller.poll.return_value = []
    assert client.poll(timeout_s=.0002) is None
    client.poller.poll.assert_called_once_with(1)


def test_poll_caps_wait_at_request_deadline_and_reconnects():
    cfg = DeployConfig.load()
    release = threading.Event()
    with closing(Loopback(cfg, on_predict=lambda _: release.wait(2))), closing(PolicyClient(cfg.policy)) as client:
        old_socket = client.socket
        client.submit({})
        start = time.monotonic()
        client.deadline = start + .005
        try:
            with pytest.raises(TimeoutError, match='timed out'):
                client.poll(timeout_s=.05)
            elapsed = time.monotonic() - start
            assert .005 <= elapsed < .04, elapsed
            assert old_socket.closed and client.socket is not old_socket
            assert client.pending is None and client.poll(timeout_s=.05) is None
        finally:
            release.set()
        ident = client.submit({})
        assert client._wait()['request_id'] == ident


@pytest.mark.parametrize('boundary_ns', [None, 7_000_000])
def test_runner_polls_to_reply_or_exact_reservation_boundary(boundary_ns):
    cfg = DeployConfig.load()
    robot, cameras, client, recorder, budget = (Mock() for _ in range(5))
    status = dict(cursor=0, remaining=0, velocity=np.zeros(7), tick_ns=0)
    robot.snapshot.side_effect = [status] * 3 + [dict(status, cursor=cfg.session.max_steps)]
    robot.drain_events.return_value = []
    reservation = SimpleNamespace(prefix_len=0, origin_ns=0, boundary_ns=boundary_ns, rtc_actions=None)
    robot.reserve.return_value = reservation, np.zeros(7), np.zeros(7)
    cameras.read_latest.return_value = {}, {}
    client.submit.return_value = 1
    budget.trigger_after.return_value = 1
    now_ns, waits = 0, []

    def poll(timeout_s):
        nonlocal now_ns
        waits.append(timeout_s)
        now_ns += round(timeout_s * 1e9)
        if boundary_ns is None and len(waits) == 2:
            return dict(request_id=1, actions=np.zeros((1, 7)), rtc_method='none')

    client.poll.side_effect = poll
    clock = Mock()
    clock.monotonic_ns.side_effect = lambda: now_ns
    clock.monotonic.side_effect = lambda: now_ns * 1e-9
    run_episode(cfg, robot, cameras, client, recorder, InferenceScheduler(cfg, budget, clock),
                RolloutHook(cfg), clock=clock)
    clock.sleep.assert_not_called()
    if boundary_ns is None:
        assert waits == pytest.approx([.005, .005])
        robot.submit.assert_called_once()
    else:
        assert waits == pytest.approx([.005, .002])
        client.cancel_pending.assert_called_once()
        assert recorder.event.call_args.kwargs['discard_reason'] == 'deadline'


@pytest.mark.parametrize('failure', ['rejected', 'timeout', 'deadline'])
def test_episode_prefill_interval_and_recovery(failure):
    cfg = DeployConfig.load(overrides=['policy.model=PI05FlowMatchingRTCInference',
                                       'trajectory.prefill_interval=2'])
    robot, cameras, client, recorder, budget = (Mock() for _ in range(5))
    prefixes = [0, 2, 2, 2, 2, 0, 2]  # Request 3 fails. Recovery has a nonzero prefix.
    expected = [False, True, False, False, True, False, True]
    status = dict(cursor=0, remaining=2, velocity=np.zeros(7), tick_ns=0)
    robot.snapshot.side_effect = [dict(status, cursor=i) for i in range(len(prefixes)) for _ in range(2)] + [
        dict(status, cursor=cfg.session.max_steps)]
    robot.drain_events.return_value = []
    robot.reserve.side_effect = [
        (SimpleNamespace(prefix_len=p, rtc_actions=np.zeros((5, 7)), origin_ns=0,
                         boundary_ns=0 if i == 2 and failure == 'deadline' else None),
         np.zeros(7), np.zeros(7)) for i, p in enumerate(prefixes)]
    cameras.read_latest.return_value = {}, {}
    budget.steps.return_value = budget.trigger_after.return_value = 1
    client.submit.side_effect = range(len(prefixes))
    replies = [dict(request_id=i, rtc_method='prefix', actions=np.zeros((5, 7))) for i in range(len(prefixes))]
    if failure == 'rejected':
        robot.submit.side_effect = [i != 2 for i in range(len(prefixes))]
    else:
        replies[2] = TimeoutError() if failure == 'timeout' else None
        robot.submit.return_value = True
    client.poll.side_effect = replies
    run_episode(cfg, robot, cameras, client, recorder, InferenceScheduler(cfg, budget), RolloutHook(cfg))
    assert [c.kwargs['reuse_prefill'] for c in client.submit.call_args_list] == expected
    for event in ('inference_request', 'prediction'):
        assert [c.kwargs['reuse_prefill'] for c in recorder.event.call_args_list
                if c.kwargs['event'] == event] == expected
    assert client.cancel_pending.call_count == int(failure == 'deadline')


def test_warmup_captures_decode_only_before_measuring():
    client = PolicyClient.__new__(PolicyClient)
    client.submit = Mock()
    client._wait = Mock(return_value=dict(actions=np.zeros((50, 7))))
    rtc = dict(actions=np.zeros((50, 7)))
    times = client.warmup({}, runs=3, rtc=rtc, prefill_interval=2)
    calls = [c.kwargs for c in client.submit.call_args_list]
    assert len(times) == 3 and calls[0]['rtc'] is None
    assert all(c['rtc'] is rtc for c in calls[1:])
    assert [c['reuse_prefill'] for c in calls] == [False, False, True, False, True, False]


@pytest.mark.parametrize('method,return_to_zero', [('prefix', True), ('guidance', True), ('none', True),
                                                  ('prefix', False)])
def test_session_dry_run(tmp_path, method, return_to_zero):
    cfg = DeployConfig.load(overrides=['robot.simulated=true', 'cameras.simulated=true',
        f'robot.homing.on_exit={int(return_to_zero)}',
        'cameras.streams.cam_high.width=32', 'cameras.streams.cam_left_wrist.width=32',
        'cameras.streams.cam_high.height=24', 'cameras.streams.cam_left_wrist.height=24',
        'cameras.streams.cam_high.warmup_frames=1', 'cameras.streams.cam_left_wrist.warmup_frames=1',
        'trajectory.rtc_initial_delay_s=0.04', 'trajectory.execute_steps=3', 'trajectory.horizon=14',
        f'trajectory.rtc_method={method}', 'session.max_steps=23', f'recorder.log_root={tmp_path}'])
    if method == 'none':
        cfg.trajectory.inference_mode = 'sync'
    server = Loopback(cfg)
    try:
        with patch('builtins.input', side_effect=['new instruction', 'q']):
            run('dry-run', cfg, interactive=True)
    finally:
        server.close()
    episodes = sorted(tmp_path.iterdir())
    assert len(episodes) == 2
    for directory in episodes:
        rows = [json.loads(line) for line in (directory/'rollout.jsonl').read_text().splitlines()]
        commands = [r for r in rows if r['event'] == 'command']
        assert [r['step'] for r in commands] == list(range(cfg.session.max_steps))
        assert list((directory/'observations').glob('*.npz'))
        for key in ('cam_high', 'cam_left_wrist'):
            assert (directory/key/'video.mp4').stat().st_size > 0
            assert (directory/key/'frames.jsonl').stat().st_size
    if method != 'none':
        assert any(rtc and rtc['config']['method'] == method for _, rtc, seed in server.requests if seed != 0)
        first = [json.loads(l) for l in (episodes[0]/'rollout.jsonl').read_text().splitlines()]
        preds = [r for r in first if r['event'] == 'prediction']
        assert any(not r['accepted'] for r in preds)
        assert any(r['accepted'] and r['prefix_len'] == 0 for r in preds[2:])
    assert server.requests[-1][0]['task_description'] == 'new instruction'
    warmup = [rtc for _, rtc, seed in server.requests if seed == 0]
    assert len(warmup) == cfg.policy.warmup_runs + 1 + (method != 'none')
    assert warmup[0] is None
    assert all((rtc['config']['method'] if rtc else 'none') == method for rtc in warmup[1:])


@pytest.mark.parametrize('method,vjp', [('none', False), ('prefix', False),
                                        ('guidance', False), ('guidance', True)])
def test_warmup_budget_excludes_first_request_on_each_path(method, vjp):
    cfg = DeployConfig.load(overrides=['trajectory.rtc_initial_delay_s=0.55', f'trajectory.rtc_method={method}',
                                       f'trajectory.rtc_use_vjp={int(vjp)}'])
    now = 0.
    seen = []

    def advance_clock(rtc):
        nonlocal now
        path = (rtc['config']['method'], rtc['config']['use_vjp']) if rtc else ('none', False)
        now += .35 if path in seen else 1.8
        seen.append(path)

    server = Loopback(cfg, on_predict=advance_clock)
    try:
        client = PolicyClient(cfg.policy)
        try:
            actions = np.zeros((50, 7), dtype=np.float32)
            rtc = _rtc_request(cfg.trajectory, actions, 10)
            with patch('deploy.core.policy_client.time') as clock:
                clock.monotonic.side_effect = lambda: now
                samples = client.warmup({'qpos': actions[0]}, runs=2, rtc=rtc)
        finally:
            client.close()
    finally:
        server.close()
    cold_paths = [('none', False)] + ([(method, vjp)] if method != 'none' else [])
    assert seen == cold_paths + [(method, vjp)] * 2
    if rtc is not None:
        wire = server.requests[1][1]
        assert wire['prefix_len'] == 10
        assert wire['config']['decay_end'] == 10 + cfg.trajectory.rtc_decay_steps
        assert wire['config']['max_guidance_weight'] == cfg.trajectory.rtc_guidance_weight
    assert samples == pytest.approx([.35, .35])
    t = cfg.trajectory
    budget = DelayBudget(cfg.robot.control_hz, t.rtc_initial_delay_s, t.rtc_margin_steps, horizon=t.horizon)
    assert budget.steps() == 19  # LingBot 30k's initial estimate before any samples.
    for sample in samples:
        budget.observe(sample)
    assert budget.steps() == 13


@pytest.mark.parametrize('return_home,exit_input', [(True, 'q'), (False, 'quit'),
                                                     (True, KeyboardInterrupt), (False, EOFError)])
def test_interactive_resets_before_operator_prompt(return_home, exit_input):
    cfg = DeployConfig.load(overrides=[f'robot.homing.on_exit={int(return_home)}'])
    original = cfg.session.instruction
    events = []
    answers = iter(['', 'new instruction', exit_input])

    def episode(*args):
        events.append(('episode', cfg.session.instruction))
        if sum(isinstance(event, tuple) for event in events) == 2:
            raise KeyboardInterrupt

    def prompt(_):
        events.append('prompt')
        answer = next(answers)
        if isinstance(answer, type):
            raise answer
        return answer

    with patch('deploy.core.runner.run_episode', side_effect=episode), patch('deploy.core.runner.PolicyClient') as client, \
            patch('deploy.core.runner.CameraHub'), patch('deploy.core.runner.RobotProcess') as robot, \
            patch('deploy.core.runner.Recorder') as recorder, patch('builtins.input', side_effect=prompt):
        client.return_value.action_horizon = cfg.trajectory.horizon
        client.return_value.cancel_pending.side_effect = lambda: events.append('cancel')
        robot.return_value.home.side_effect = lambda: events.append('home')
        robot.return_value.hold.side_effect = lambda: events.append('hold')
        robot.return_value.drain_events.side_effect = lambda: [dict(event='last command')]
        recorder.return_value.event.side_effect = lambda event: events.append(event)
        recorder.return_value.close.side_effect = lambda: events.append('flush')
        run('dry-run', cfg, interactive=True)
        robot.return_value.close.assert_any_call(return_to_zero=False)
    expected = []
    for instruction in [original, original, 'new instruction']:
        expected.extend([('episode', instruction), 'cancel', 'home' if return_home else 'hold',
                         'last command', 'flush', 'prompt'])
    assert events == expected


def test_compress_cancel_and_wrong_identity():
    cfg = DeployConfig.load()
    server = Loopback(cfg)
    try:
        with pytest.raises(ValueError, match='identity'):
            PolicyClient(replace(cfg.policy, model='wrong'))
        client = PolicyClient(replace(cfg.policy, compress=True))
        try:
            obs = {'cam_high': np.zeros((32, 32, 3), np.uint8)}
            client.submit(obs, seed=10)
            client.cancel_pending()
            ident = client.submit(obs, seed=11)
            deadline = time.monotonic()+2
            while (result := client.poll()) is None:
                assert time.monotonic() < deadline
                time.sleep(.005)
            assert result['request_id'] == ident
            assert server.requests[-1][0]['cam_high']['__jpeg__']
            assert server.requests[-1][2] == 11
        finally:
            client.close()
    finally:
        server.close()
    assert all(local_endpoint(x) for x in ('tcp://127.0.0.1:2', 'tcp://localhost:2', 'ipc:///tmp/a'))
    assert not local_endpoint('tcp://gpu.example:5555')


@pytest.mark.parametrize('client_path,server_path,accepted', [
    ('pi05-lora-15000step/model.safetensors', 'pi05-lora-15000step/model.safetensors', True),
    ('global_step_15000/hf_ckpt', 'global_step_15000/hf_ckpt', True),
    ('lingbot_panthera_action-expert-only/30k', 'lingbot_panthera_action-expert-only/30k', True),
    ('15k/model.safetensors', '30k/model.safetensors', False),
    ('global_step_15000/hf_ckpt', 'global_step_30000/hf_ckpt', False),
    ('15k/hf_ckpt/model.safetensors', '30k/hf_ckpt/model.safetensors', False),
    ('checkpoints/model.safetensors', 'checkpoints/model.safetensors', False),
])
def test_remote_checkpoint_identity_over_loopback(client_path, server_path, accepted):
    cfg = DeployConfig.load(overrides=['policy.checkpoint=/home/robot/' + client_path])
    server = Loopback(cfg, '/data/gpu/' + server_path)
    try:
        if accepted:
            client = PolicyClient(cfg.policy)
            client.close()
        else:
            with pytest.raises(ValueError, match='identity'):
                PolicyClient(cfg.policy)
    finally:
        server.close()


@pytest.mark.parametrize('open_on_start', [True, False])
def test_open_gripper_on_start_sets_initial_policy_qpos(tmp_path, open_on_start):
    cfg = DeployConfig.load(overrides=[
        'robot.simulated=true', 'cameras.simulated=true',
        f'robot.gripper.open_on_start={str(open_on_start).lower()}',
        'robot.homing.on_exit=false',
        'cameras.streams.cam_high.width=32', 'cameras.streams.cam_left_wrist.width=32',
        'cameras.streams.cam_high.height=24', 'cameras.streams.cam_left_wrist.height=24',
        'cameras.streams.cam_high.warmup_frames=1', 'cameras.streams.cam_left_wrist.warmup_frames=1',
        'trajectory.inference_mode=sync', 'trajectory.rtc_method=none',
        'trajectory.execute_steps=3', 'trajectory.horizon=14',
        'session.max_steps=4', f'recorder.log_root={tmp_path}',
    ])
    server = Loopback(cfg)
    try:
        run('dry-run', cfg, interactive=False)
    finally:
        server.close()
    episode_reqs = [obs for obs, _, seed in server.requests if seed != 0]
    assert episode_reqs
    qpos = _decode_array(episode_reqs[0]['qpos'])
    assert qpos[6] == pytest.approx(1.0 if open_on_start else 0.0)


def test_interactive_opens_gripper_after_prompt_and_before_episode():
    cfg = DeployConfig.load(overrides=['robot.homing.on_exit=true'])
    events = []
    answers = iter(['', 'q'])

    with patch('deploy.core.runner.run_episode', side_effect=lambda *a: events.append('episode')), \
            patch('deploy.core.runner.PolicyClient') as client, patch('deploy.core.runner.CameraHub'), \
            patch('deploy.core.runner.RobotProcess') as robot, patch('deploy.core.runner.Recorder'), \
            patch('builtins.input', side_effect=lambda _: (events.append('prompt'), next(answers))[1]):
        client.return_value.action_horizon = cfg.trajectory.horizon
        robot.return_value.open_gripper.side_effect = lambda: events.append('open_gripper')
        robot.return_value.home.side_effect = lambda: events.append('home')
        robot.return_value.drain_events.side_effect = lambda: []
        run('dry-run', cfg, interactive=True)
    assert events == ['open_gripper', 'episode', 'home', 'prompt',
                      'open_gripper', 'episode', 'home', 'prompt']
