"""One capture thread per stream, with bounded callback dispatch."""
import logging
import queue
import threading
import time

from .base import CameraRegistry


class CameraHub:
    def __init__(self, config, on_frame=None):
        self.config, self.on_frame = config, on_frame
        self.camera_keys = tuple(config.streams)
        self.streams = {}
        self.condition = threading.Condition()
        self.stop = threading.Event()
        self.latest, self.threads = {}, []
        self.error = None
        self.callback_queue = queue.Queue(maxsize=max(8, 4 * len(self.camera_keys)))
        self.callback_drops = 0
        try:
            self._thread(self._dispatch)
            for key, c in config.streams.items():
                factory = CameraRegistry.get('simulated' if config.simulated else c.backend)
                stream = self.streams[key] = factory(key, c)
                stream.start()
                self._thread(self._capture, key, stream, c.timeout_ms)
            deadline = time.monotonic() + max(c.timeout_ms / 1000 + 2 * c.warmup_frames / c.fps
                                              for c in config.streams.values())
            with self.condition:
                while any(k not in self.latest or self.latest[k][1]['sequence'] + 1 < c.warmup_frames
                          for k, c in config.streams.items()):
                    self.health()
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError('Camera warmup timed out')
                    self.condition.wait(remaining)
        except BaseException:
            self.close()
            raise

    def _thread(self, func, *args):
        thread = threading.Thread(target=func, args=args, daemon=True)
        thread.start()
        self.threads.append(thread)

    def _dispatch(self):
        while not self.stop.is_set():
            try:
                callback, args = self.callback_queue.get(timeout=.1)
            except queue.Empty:
                continue
            try:
                callback(*args)
            except Exception:
                logging.exception('Camera frame callback failed')

    def _capture(self, key, stream, timeout_ms):
        previous, sequence = None, 0
        try:
            while not self.stop.is_set():
                frame = stream.read_frame(timeout_ms)
                rgb, meta = frame.rgb, frame.meta.copy()
                number = meta.get('frame_number', sequence)
                if number == previous:
                    continue
                if previous is not None and number < previous:
                    raise RuntimeError(f'Frame counter went backwards: {key}')
                meta.setdefault('host_monotonic_ns', time.monotonic_ns())
                meta.setdefault('host_time_ns', time.time_ns())
                meta.update(sequence=sequence, missing_before=number-previous-1 if previous is not None else 0)
                with self.condition:
                    self.latest[key] = (rgb, meta)
                    self.condition.notify_all()
                callback = self.on_frame
                if callback:
                    try:
                        self.callback_queue.put_nowait((callback, (key, rgb, meta.copy())))
                    except queue.Full:
                        self.callback_drops += 1
                previous, sequence = number, sequence + 1
        except Exception as exc:
            if not self.stop.is_set():
                with self.condition:
                    self.error = exc
                    self.condition.notify_all()

    def health(self):
        if self.error is not None:
            raise RuntimeError(f'Camera capture failed: {self.error}') from self.error
        if self.stop.is_set():
            raise RuntimeError('Cameras closed')

    def read_latest(self, max_age_s=None):
        with self.condition:
            self.health()
            images = {k: self.latest[k][0] for k in self.camera_keys}
            frames = {k: self.latest[k][1].copy() for k in self.camera_keys}
        stamps = [m['host_monotonic_ns'] for m in frames.values()]
        age = self.config.max_age_s if max_age_s is None else max_age_s
        if time.monotonic_ns() - min(stamps) > age * 1e9:
            raise TimeoutError('Stale camera frame')
        if max(stamps) - min(stamps) > self.config.max_skew_s * 1e9:
            raise TimeoutError('Camera frame skew exceeds limit')
        return images, frames

    def close(self):
        self.stop.set()
        errors = []
        for pipeline in self.streams.values():
            try:
                pipeline.stop()
            except Exception as exc:
                errors.append(str(exc))
        self.streams.clear()
        for thread in self.threads:
            thread.join(max(c.timeout_ms for c in self.config.streams.values()) / 1000 + 1)
        if errors:
            raise RuntimeError(f'Camera shutdown failed: {errors}')
