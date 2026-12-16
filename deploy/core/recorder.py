"""Per-episode best-effort telemetry. The control process performs no file I/O."""
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import queue
import selectors
import shutil
import subprocess
import threading
import time

import numpy as np

from .config import _check_resolved
from .types import COMMAND


class H264VideoWriter:
    """One FFmpeg process per camera; RGB input, H.264/yuv420p MP4 output."""
    def __init__(self, directory, *, width, height, fps, crf, flush_timeout_s):
        self.flush_timeout_s = flush_timeout_s
        self.error_path = Path(directory) / 'encoder.log'
        executable = shutil.which('ffmpeg')
        if executable is None:
            # The panthera environment also ships a standalone libx264 binary.
            from imageio_ffmpeg import get_ffmpeg_exe
            executable = get_ffmpeg_exe()
        self.error_log = self.error_path.open('wb')
        command = [
            executable, '-hide_banner', '-loglevel', 'error', '-nostdin', '-n',
            '-f', 'rawvideo', '-pixel_format', 'rgb24',
            '-video_size', f'{width}x{height}',
            '-framerate', str(fps), '-i', 'pipe:0', '-an',
            '-c:v', 'libx264', '-preset', 'veryfast', '-tune', 'zerolatency',
            '-crf', str(crf), '-pix_fmt', 'yuv420p',
            '-threads', '2', '-filter_threads', '1', '-g', str(fps),
            # Fragmented MP4 avoids keeping the entire index until shutdown.
            '-movflags', '+frag_keyframe+empty_moov+default_base_moof',
            str(Path(directory) / 'video.mp4'),
        ]
        try:
            self.proc = subprocess.Popen(command, stdin=subprocess.PIPE,
                                         stdout=subprocess.DEVNULL, stderr=self.error_log,
                                         bufsize=0, start_new_session=True)
        except BaseException:
            self.error_log.close()
            raise
        os.set_blocking(self.proc.stdin.fileno(), False)

    def write(self, rgb):
        data = memoryview(np.ascontiguousarray(rgb)).cast('B')
        deadline = time.monotonic() + self.flush_timeout_s
        with selectors.DefaultSelector() as selector:
            selector.register(self.proc.stdin, selectors.EVENT_WRITE)
            while data:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError('H.264 encoder input timed out')
                if self.proc.poll() is not None:
                    raise RuntimeError(f'H.264 encoder exited; see {self.error_path}')
                if not selector.select(min(remaining, .1)):
                    continue
                try:
                    written = os.write(self.proc.stdin.fileno(), data)
                except BlockingIOError:
                    continue
                if written == 0:
                    raise OSError('H.264 encoder accepted zero bytes')
                data = data[written:]

    def abort(self):
        if self.proc.poll() is None:
            self.proc.kill()

    def close(self):
        try:
            self.proc.stdin.close()
            try:
                code = self.proc.wait(timeout=self.flush_timeout_s)
            except subprocess.TimeoutExpired:
                self.abort()
                self.proc.wait(timeout=5)
                raise TimeoutError('H.264 encoder finalization timed out')
            if code != 0:
                raise RuntimeError(f'H.264 encoder exited with status {code}; see {self.error_path}')
        finally:
            self.error_log.close()


@dataclass(frozen=True)
class RecorderPolicy:
    strict_init: bool = False
    sync_events: bool = False
    track_segments: bool = False


class Recorder:
    def __init__(self, directory, config, cameras, parameters, *, camera_keys=None, policy=RecorderPolicy()):
        self.directory, self.config = Path(directory), config
        self.policy = policy
        self.camera_keys = tuple(cameras.streams if camera_keys is None else camera_keys)
        _check_resolved(parameters)
        parameters = dict(parameters, camera_keys=self.camera_keys)
        self.owns_directory = False
        self.segments = []
        self.total_steps = self.human_steps = 0
        self.queue = queue.Queue(maxsize=config.recording_queue_size)
        self.done = threading.Event()
        self.lock = threading.Lock()
        self.dropped_frames = 0
        self.last_warning = -float('inf')
        self.writers, self.files = {}, {}
        self.counts = dict.fromkeys(self.camera_keys, 0)
        self.observations = None
        try:
            self.directory.mkdir(parents=True, exist_ok=False)
            self.owns_directory = True
            (self.directory / 'parameters.json').write_text(json.dumps(parameters, indent=2))
            self.files['rollout'] = (self.directory / 'rollout.jsonl').open('w')
            if config.save_observations:
                obs_dir = self.directory / 'observations'
                obs_dir.mkdir()
                self.observations = obs_dir
            for key in self.camera_keys:
                stream = cameras.streams[key]
                path = self.directory / key
                path.mkdir()
                self.files[key] = (path / 'frames.jsonl').open('w')
                try:
                    self.writers[key] = H264VideoWriter(
                        path, width=stream.width, height=stream.height, fps=stream.fps,
                        crf=config.recording_video_crf, flush_timeout_s=config.recording_flush_timeout_s)
                except Exception as exc:
                    if self.policy.strict_init:
                        raise
                    self._drop(exc)
        except Exception as exc:
            if self.policy.strict_init:
                for resource in [*self.writers.values(), *self.files.values()]:
                    resource.close()
                raise
            self._drop(exc)
        self.worker = threading.Thread(target=self._run, name='episode-recorder', daemon=True)
        self.worker.start()

    def _drop(self, exc):
        with self.lock:
            self.dropped_frames += 1
            now = time.monotonic()
            if now - self.last_warning >= 2:
                self.last_warning = now
                logging.warning('Recording incomplete (%d dropped): %s', self.dropped_frames, exc)

    def _enqueue(self, kind, data):
        if not self.done.is_set():
            try:
                self.queue.put_nowait((kind, data))
            except queue.Full:
                self._drop('queue full')

    def on_frame(self, key, rgb, metadata):
        self._enqueue('frame', (key, rgb, metadata))

    def event(self, **data):
        if self.policy.sync_events:
            # Camera queue pressure must never drop collection labels.
            self.files['rollout'].write(json.dumps(data) + '\n')
        else:
            self._enqueue('event', data)
        if self.policy.track_segments and data['event'] == COMMAND:
            step = data['step']
            if step != self.total_steps:
                raise RuntimeError(f'Missing command before step {step}')
            self.total_steps += 1
            self.human_steps += int(data['action_source'] == 'human')
            if not self.segments or self.segments[-1]['segment_id'] != data['segment_id']:
                self.segments.append(dict(segment_id=data['segment_id'], source=data['action_source'], start_step=step))
            self.segments[-1]['end_step'] = step

    def finish(self, mode, config, success, score):
        meta = dict(episode_id=self.directory.name, mode=mode, instruction=config.session.instruction,
                    policy_model=config.policy.model if mode == 'dagger' else None,
                    checkpoint_dir=config.policy.checkpoint if mode == 'dagger' else None,
                    success=success, score=score, total_steps=self.total_steps, human_steps=self.human_steps,
                    intervention_ratio=self.human_steps/max(1, self.total_steps), segments=self.segments)
        (self.directory / 'episode_meta.json').write_text(json.dumps(meta, indent=2))

    def discard(self):
        self.close()
        if self.worker.is_alive():
            raise TimeoutError('Recorder still writing; cannot discard')
        if self.owns_directory:
            shutil.rmtree(self.directory)
            self.owns_directory = False

    def observation(self, chunk, obs):
        if self.config.save_observations:
            self._enqueue('observation', (chunk, obs))

    def _run(self):
        try:
            while not self.done.is_set() or not self.queue.empty():
                try:
                    kind, data = self.queue.get(timeout=.05)
                except queue.Empty:
                    continue
                try:
                    if kind == 'frame':
                        key, rgb, metadata = data
                        self.writers[key].write(rgb)
                        metadata = dict(metadata, file='video.mp4', video_frame_index=self.counts[key])
                        self.counts[key] += 1
                        self.files[key].write(json.dumps(metadata) + '\n')
                    elif kind == 'event':
                        self.files['rollout'].write(json.dumps(data) + '\n')
                    else:
                        chunk, obs = data
                        if self.observations is None:
                            raise OSError('Observation directory unavailable')
                        np.savez(self.observations / f'{chunk:05d}.npz', **obs)
                except Exception as exc:
                    self._drop(exc)
        finally:
            for resource in [*self.writers.values(), *self.files.values()]:
                try:
                    resource.close()
                except Exception as exc:
                    self._drop(exc)

    def close(self):
        self.done.set()
        self.worker.join(self.config.recording_flush_timeout_s)
        if self.worker.is_alive():
            self._drop('flush timeout')
            for writer in self.writers.values():
                try:
                    writer.abort()
                except Exception as exc:
                    self._drop(exc)
            self.worker.join(1)
