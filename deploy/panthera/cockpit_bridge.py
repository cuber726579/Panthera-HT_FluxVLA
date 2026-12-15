"""Persistent station socket. Only the session thread owns the robot command pipe."""
import base64
from contextlib import suppress
from dataclasses import asdict
import io
import json
import queue
import signal
import socket
import struct
import threading
import time

from .recorder import Recorder
from .robot import Health, protected_cleanup
from .runner import _closing, _episode_directory, run_episode


def _jpeg(rgb):
    h, w = rgb.shape[:2]
    scale = min(1., 320 / w, 240 / h)
    size = max(1, round(w * scale)), max(1, round(h * scale))
    try:
        import cv2
    except ImportError:
        try:
            from PIL import Image
        except ImportError:
            return None
        out = io.BytesIO()
        Image.fromarray(rgb).resize(size).save(out, 'JPEG', quality=68)
        data = out.getvalue()
    else:
        image = cv2.cvtColor(cv2.resize(rgb, size), cv2.COLOR_RGB2BGR)
        ok, data = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 68])
        if not ok:
            return None
    return base64.b64encode(data).decode('ascii')


class Bridge:
    def __init__(self, sock, config, robot):
        self.sock, self.config, self.robot = sock, config, robot
        self.writes = threading.Lock()
        self.lock = threading.RLock()
        self.requests = queue.Queue()
        self.exit = threading.Event()
        self.phase = 'standby'
        self.index = 0
        self.reason = None
        self.latency = None
        self.pending = []

    def send(self, kind, **data):
        packet = (json.dumps(dict(type=kind, **data), ensure_ascii=False) + '\n').encode()
        try:
            with self.writes:
                self.sock.sendall(packet)
        except OSError:
            self.exit.set()

    def announce(self, phase, message):
        self.phase = phase
        self.send('phase', phase=phase, episodeIndex=self.index, message=message,
                  task=self.config.session.instruction)

    def ack(self, seq, ok=True, message='控制指令已生效', **data):
        if seq is not None:
            self.send('control_ack', sequence=seq, ok=ok, message=message, **data)

    def handle(self, msg):
        cmd, seq = msg.get('command'), msg.get('sequence')
        with self.lock:
            if cmd == 'stop_session':
                self.exit.set()
                self.robot.park_interrupt.value = max(1, self.robot.park_interrupt.value)
                self.ack(seq)
            elif cmd in ('end_episode', 'emergency_hold'):
                emergency = cmd == 'emergency_hold' or msg.get('emergency') is True
                if self.phase == 'standby':
                    if emergency:
                        self.requests.put(('hold', None))
                    self.ack(seq)
                else:
                    if self.reason != 'emergency_hold':
                        self.reason = 'emergency_hold' if emergency else 'end_episode'
                    self.robot.park_interrupt.value = 2 if self.reason == 'emergency_hold' else 1
                    self.pending.append(seq)
            elif cmd in ('start_episode', 'update_task'):
                task = msg.get('task')
                if cmd == 'update_task' or 'task' in msg:
                    if (not isinstance(task, str) or not task.strip() or len(task) > 512
                            or any(ord(c) < 32 or 127 <= ord(c) <= 159 or c in '\u2028\u2029' for c in task)):
                        return self.ack(seq, False, '请输入单行任务指令')
                if cmd == 'update_task':
                    self.config.session.instruction = task.strip()
                    return self.ack(seq, message='任务指令已更新', task=task.strip())
                if self.phase != 'standby':
                    return self.ack(seq, False, '当前不在待命状态')
                limit = msg.get('maxSteps', self.config.session.max_steps)
                if (type(limit) is not int or not 1 <= limit <= 108000
                        or any(type(msg[k]) is not bool for k in ('returnToZeroOnExit', 'openGripperOnStart') if k in msg)):
                    return self.ack(seq, False, '无效的回合参数')
                self.phase = 'starting'
                self.reason = None
                self.robot.park_interrupt.value = 0
                if task:
                    self.config.session.instruction = task.strip()
                self.requests.put(('start', msg))
            else:
                self.ack(seq, False, '未知控制指令')

    def stop_session(self, *_):
        self.exit.set()
        if not self.robot.park_interrupt.value:
            self.robot.park_interrupt.value = 1

    def read(self):
        try:
            with self.sock.makefile('rb') as stream:
                for line in stream:
                    msg = json.loads(line)
                    if isinstance(msg, dict):
                        self.handle(msg)
                    if self.exit.is_set():
                        break
        except (ValueError, OSError):
            pass
        finally:
            self.stop_session()

    def preview(self, cameras, dual):
        target_fps = max(1, min(30, int(getattr(self.config.cameras, 'camera_fps', 30) or 30)))
        interval = 1.0 / target_fps
        last_seq = {}
        roles = [('head', 'cam_high'), ('wrist', 'cam_left_wrist')]
        deadline = time.monotonic()
        while not self.exit.is_set():
            with cameras.condition:
                # The two camera clocks are independent. Allow a late frame a
                # fraction of a period without slowing down the other camera.
                cameras.condition.wait_for(
                    lambda: all(key in cameras.latest and
                                cameras.latest[key][1].get('sequence') != last_seq.get(key)
                                for _, key in roles),
                    timeout=max(0., deadline + interval / 3 - time.monotonic()))
                frames = dict(cameras.latest)
            with self.robot.lock:
                row = self.robot.state.copy()
            measured = row['measured']
            joints = {f'joint{i + 1}.pos': float(measured[i]) for i in range(6)}
            joints['gripper.pos'] = float(measured[6])
            encoded = {}
            for role, key in roles:
                if key not in frames:
                    continue
                rgb, meta = frames[key]
                seq = meta.get('sequence')
                if seq is not None and last_seq.get(key) == seq:
                    continue
                jpg = _jpeg(rgb)
                if jpg is not None:
                    encoded[role] = jpg
                    if seq is not None:
                        last_seq[key] = seq
            self.send('preview', phase=self.phase, episodeIndex=self.index, joints=joints,
                      qpos=[round(float(x), 5) for x in measured],
                      target=[round(float(x), 5) for x in row['last_target']],
                      velocity=[round(float(x), 4) for x in row['velocity']], health=Health(int(row['health'])).name,
                      controlMode=str(row['control_mode']) or self.config.robot.control_mode,
                      holdReason=str(row['hold_reason']), step=int(row['step' if dual else 'cursor']),
                      cursor=int(row['cursor']), remaining=int(row['remaining']),
                      maxSteps=self.config.session.max_steps, controlHz=self.config.robot.control_hz,
                      horizon=self.config.trajectory.horizon, latencyMs=self.latency,
                      cameras=encoded)
            deadline += interval
            now = time.monotonic()
            if deadline <= now:
                deadline += (int((now - deadline) / interval) + 1) * interval
            self.exit.wait(deadline - now)

    def prediction(self, elapsed):
        self.latency = elapsed * 1000

    def stopped(self):
        return self.reason or self.exit.is_set()


def cockpit_session(path, mode, config, robot, cameras, client, budget, trigger):
    dual = trigger is not None
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        workers = []
        bridge = Bridge(sock, config, robot)
        def stop_session(*_):
            bridge.stop_session()

        stop_session.flag_only = True
        previous = signal.signal(signal.SIGINT, stop_session)
        try:
            sock.connect(str(path))
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDTIMEO, struct.pack("ll", 0, 250000))
            bridge.announce('standby', '机械臂与双路相机已连接待命')
            for target, args in [(bridge.read, ()), (bridge.preview, (cameras, dual))]:
                worker = threading.Thread(target=target, args=args, daemon=True)
                worker.start()
                workers.append(worker)
            while not bridge.exit.is_set():
                try:
                    action, msg = bridge.requests.get(timeout=.1)
                except queue.Empty:
                    robot.snapshot()
                    cameras.health()
                    continue
                if action == 'hold':
                    robot.hold()
                    continue
                config.session.max_steps = msg.get('maxSteps', config.session.max_steps)
                robot.episode_limit.value = config.session.max_steps
                r = config.robot
                r.return_to_zero_on_exit = msg.get('returnToZeroOnExit', r.return_to_zero_on_exit)
                r.open_gripper_on_start = msg.get('openGripperOnStart', r.open_gripper_on_start)
                bridge.index += 1
                bridge.latency = None
                directory = _episode_directory(config.recorder.log_root, mode)
                with _closing(Recorder(directory, config.recorder, config.cameras, asdict(config))) as recorder:
                    cameras.on_frame = recorder.on_frame
                    began = False
                    completed = False
                    try:
                        bridge.announce('running', '本轮已开始')
                        bridge.ack(msg.get('sequence'))
                        if r.open_gripper_on_start and mode != 'teleop' and not bridge.stopped():
                            robot.open_gripper()
                        if dual and not bridge.stopped():
                            robot.begin_episode(mode)
                            began = True
                        run_episode(config, robot, cameras, client, recorder, budget, trigger,
                                    should_stop=bridge.stopped, on_prediction=bridge.prediction)
                        completed = True
                    finally:
                        with protected_cleanup():
                            steps = 0
                            if dual:
                                count = robot.hold()
                                steps = count if began else 0
                            else:
                                cameras.on_frame = None
                            if client:
                                client.cancel_pending()
                            if dual:
                                deadline = time.monotonic() + 2
                                while recorder.total_steps < steps:
                                    for event in robot.drain_events():
                                        recorder.event(**event)
                                    if time.monotonic() > deadline:
                                        raise RuntimeError('Missing end of episode telemetry')
                                    time.sleep(.001)
                                cameras.on_frame = None
                            parked = 'hold'
                            if completed and r.return_to_zero_on_exit and bridge.reason != 'emergency_hold':
                                bridge.announce('homing', '正在平滑减速并安全回零…')
                                count = robot.home()
                                if not dual:
                                    steps = count
                                parked = 'home'
                            elif not dual:
                                steps = robot.hold()
                            for event in robot.drain_events():
                                recorder.event(**event)
                    if dual:
                        recorder.finish(mode, config, None, None)
                with bridge.lock:
                    emergency = bridge.reason == 'emergency_hold'
                    if emergency and parked == 'home':
                        robot.hold()
                        parked = 'hold'
                    bridge.send('episode_finished', episodeIndex=bridge.index, steps=steps,
                                durationS=round(steps / r.control_hz, 2), task=config.session.instruction,
                                directory=str(directory), parked=parked, emergency=emergency,
                                humanSteps=recorder.human_steps if dual else 0)
                    for seq in bridge.pending:
                        bridge.ack(seq)
                    bridge.pending.clear()
                    bridge.announce('standby', '本轮已结束并进入待命，可随时开始下一轮')
        finally:
            cameras.on_frame = None
            bridge.exit.set()
            with suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)
            for worker in workers:
                worker.join()
            signal.signal(signal.SIGINT, previous)
            robot.close(return_to_zero=False)
