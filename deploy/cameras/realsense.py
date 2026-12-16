"""RealSense RGB capture for RGB Camera and Stereo Module sensors."""
import logging

import numpy as np

from deploy.core.types import CameraFrame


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


def _configure_color_sensor(rs, profile, key, *, exposure, gain, white_balance, power_line_frequency):
    if all(v is None for v in (exposure, gain, white_balance, power_line_frequency)):
        return
    sensor = _color_sensor(rs, profile, key)
    requested = (
        (rs.option.power_line_frequency, power_line_frequency, 'power_line_frequency'),
        (rs.option.exposure, exposure, 'exposure'),
        (rs.option.gain, gain, 'gain'),
        (rs.option.white_balance, white_balance, 'white_balance'),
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
    logging.info('%s manual color options applied: exposure=%s gain=%s white_balance=%s power_line_frequency=%s',
                 key, exposure, gain, white_balance, power_line_frequency)


class RealSenseStream:
    options = ('exposure', 'gain', 'white_balance', 'power_line_frequency')

    @classmethod
    def validate(cls, config):
        opts = config.plugin_options()
        serial = opts.get('serial')
        if not isinstance(serial, str) or not serial:
            raise ValueError('Expected RealSense serial number')
        unknown = set(opts) - {'serial', *cls.options}
        if unknown:
            raise ValueError(f'Unknown RealSense camera options: {sorted(unknown)}')
        for name in cls.options:
            value = opts.get(name)
            if value is None:
                continue
            if (type(value) is not int or value < 0 or
                    name in ('exposure', 'white_balance') and value == 0 or
                    name == 'power_line_frequency' and value > 3):
                raise ValueError(f'Invalid RealSense {name}: {value}')
        return serial

    def __init__(self, key, config):
        self.key, self.config = key, config
        self.pipeline = None

    def start(self):
        import pyrealsense2 as rs
        c = self.config
        pipeline, settings = rs.pipeline(), rs.config()
        settings.enable_device(c.serial)
        settings.enable_stream(rs.stream.color, c.width, c.height, rs.format.rgb8, c.fps)
        profile = pipeline.start(settings)
        self.pipeline = pipeline
        try:
            _configure_color_sensor(rs, profile, self.key, **{k: getattr(c, k, None) for k in self.options})
        except BaseException:
            self.stop()
            raise

    def read_frame(self, timeout_ms):
        frame = self.pipeline.wait_for_frames(timeout_ms).get_color_frame()
        if not frame:
            raise RuntimeError(f'Missing RGB frame: {self.key}')
        return CameraFrame(self.key, np.asanyarray(frame.get_data()).copy(), dict(
            frame_number=frame.get_frame_number(), serial=self.config.serial,
            device_timestamp_ms=frame.get_timestamp(), timestamp_domain=str(frame.get_frame_timestamp_domain())))

    def stop(self):
        if self.pipeline is not None:
            try:
                self.pipeline.stop()
            finally:
                self.pipeline = None
