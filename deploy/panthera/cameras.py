"""Dual RGB streams with immutable snapshots and bounded callback dispatch."""
import logging
import queue
import threading
import time

import numpy as np

CAMERA_KEYS = ('cam_high', 'cam_left_wrist')


def _color_sensor(rs, profile, key):
    sensors = profile.get_device().query_sensors()
    for sensor in sensors:
        if any(sp.stream_type() == rs.stream.color for sp in sensor.get_active_streams()):
            return sensor
    for sensor in sensors:
        if sensor.is_color_sensor():
            return sensor
    raise RuntimeError(f'No active color sensor found for {key}')


def _set_sensor_option(sensor, option, value, key, label):
    try:
        sensor.set_option(option, value)
    except Exception as exc:
        detail = ''
        try:
            opt_range = sensor.get_option_range(option)
            detail = (f' (supported range: min={opt_range.min}, max={opt_range.max}, '
                      f'step={opt_range.step}, default={opt_range.default})')
        except Exception:
            pass
        raise ValueError(f'{key}: failed to set {label}={value}{detail}: {exc}') from exc


def _configure_color_sensor(rs, profile, key, *, exposure, gain, white_balance, hue, power_line_frequency):
    if all(v is None for v in (exposure, gain, white_balance, hue, power_line_frequency)):
        return
    sensor = _color_sensor(rs, profile, key)
    requested = (
        (rs.option.power_line_frequency, power_line_frequency, 'power_line_frequency'),
        (rs.option.exposure, exposure, 'exposure'),
        (rs.option.gain, gain, 'gain'),
        (rs.option.white_balance, white_balance, 'white_balance'),
        (rs.option.hue, hue, 'hue'),
    )
    unsupported = [label for opt, val, label in requested if val is not None and not sensor.supports(opt)]
    if unsupported:
        raise ValueError(f'{key}: color sensor does not support options: {unsupported}')
    if power_line_frequency is not None:
        _set_sensor_option(sensor, rs.option.power_line_frequency, power_line_frequency, key, 'power_line_frequency')
    if exposure is not None or gain is not None:
        if sensor.supports(rs.option.enable_auto_exposure):
            _set_sensor_option(sensor, rs.option.enable_auto_exposure, 0, key, 'enable_auto_exposure')
        if exposure is not None:
            _set_sensor_option(sensor, rs.option.exposure, exposure, key, 'exposure')
        if gain is not None:
            _set_sensor_option(sensor, rs.option.gain, gain, key, 'gain')
    if white_balance is not None:
        if sensor.supports(rs.option.enable_auto_white_balance):
            _set_sensor_option(sensor, rs.option.enable_auto_white_balance, 0, key, 'enable_auto_white_balance')
        _set_sensor_option(sensor, rs.option.white_balance, white_balance, key, 'white_balance')
    if hue is not None:
        _set_sensor_option(sensor, rs.option.hue, hue, key, 'hue')
    logging.info('%s manual color options applied: exposure=%s gain=%s white_balance=%s hue=%s power_line_frequency=%s',
                 key, exposure, gain, white_balance, hue, power_line_frequency)


class Cameras:
    def __init__(self, config, on_frame=None):
        self.config, self.on_frame = config, on_frame
        self.condition = threading.Condition()
        self.stop = threading.Event()
        self.latest, self.pipelines, self.threads = {}, [], []
        self.error = None
        self.callback_queue = queue.Queue(maxsize=8)
        self.callback_drops = 0
        try:
            self._thread(self._dispatch)
            if not config.simulated:
                import pyrealsense2 as rs
            for key, role in (('cam_high', 'head'), ('cam_left_wrist', 'wrist')):
                serial = getattr(config, f'{role}_serial')
                pipeline = None
                if not config.simulated:
                    pipeline, settings = rs.pipeline(), rs.config()
                    settings.enable_device(serial)
                    settings.enable_stream(rs.stream.color, config.camera_width, config.camera_height,
                                           rs.format.rgb8, config.camera_fps)
                    profile = pipeline.start(settings)
                    self.pipelines.append(pipeline)
                    _configure_color_sensor(
                        rs, profile, key,
                        exposure=getattr(config, f'{role}_exposure'), gain=getattr(config, f'{role}_gain'),
                        white_balance=getattr(config, f'{role}_white_balance'), hue=getattr(config, f'{role}_hue'),
                        power_line_frequency=config.power_line_frequency,
                    )
                self._thread(self._capture, key, serial, pipeline)
            deadline = time.monotonic() + config.camera_timeout_ms / 1000 + 2*config.camera_warmup_frames/config.camera_fps
            with self.condition:
                while any(self.latest.get(k, (None, {'sequence': -1}))[1]['sequence'] + 1 <
                          config.camera_warmup_frames for k in CAMERA_KEYS):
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

    def _capture(self, key, serial, pipeline):
        previous, sequence = None, 0
        c = self.config
        try:
            while not self.stop.is_set():
                if pipeline is None:
                    if self.stop.wait(1/c.camera_fps):
                        break
                    rgb = np.zeros((c.camera_height, c.camera_width, 3), np.uint8)
                    number, timestamp, domain = sequence, time.monotonic()*1000, 'simulated'
                else:
                    frame = pipeline.wait_for_frames(c.camera_timeout_ms).get_color_frame()
                    if not frame:
                        raise RuntimeError(f'Missing RGB frame: {key}')
                    number = frame.get_frame_number()
                    if number == previous:
                        continue
                    if previous is not None and number < previous:
                        raise RuntimeError(f'Frame counter went backwards: {key}')
                    rgb = np.asanyarray(frame.get_data()).copy()
                    timestamp, domain = frame.get_timestamp(), str(frame.get_frame_timestamp_domain())
                rgb.flags.writeable = False
                meta = dict(frame_number=number, sequence=sequence, serial=serial, device_timestamp_ms=timestamp,
                            timestamp_domain=domain, host_monotonic_ns=time.monotonic_ns(), host_time_ns=time.time_ns(),
                            missing_before=number-previous-1 if previous is not None else 0)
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
            images = {k: self.latest[k][0] for k in CAMERA_KEYS}
            frames = {k: self.latest[k][1].copy() for k in CAMERA_KEYS}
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
        for pipeline in self.pipelines:
            try:
                pipeline.stop()
            except Exception as exc:
                errors.append(str(exc))
        self.pipelines.clear()
        for thread in self.threads:
            thread.join(self.config.camera_timeout_ms/1000 + 1)
        if errors:
            raise RuntimeError(f'Camera shutdown failed: {errors}')
