import threading
import time

import numpy as np

from deploy.core.types import CameraFrame


class SimulatedStream:
    def __init__(self, key, config):
        self.key, self.config = key, config
        self.stopped = threading.Event()
        self.number = 0

    def start(self):
        self.stopped.clear()

    def read_frame(self, timeout_ms):
        if self.stopped.wait(1 / self.config.fps):
            raise RuntimeError('Simulation stopped')
        rgb = np.zeros((self.config.height, self.config.width, 3), np.uint8)
        meta = dict(frame_number=self.number, serial=getattr(self.config, 'serial', self.key),
                    device_timestamp_ms=time.monotonic() * 1000, timestamp_domain='simulated')
        self.number += 1
        return CameraFrame(self.key, rgb, meta)

    def stop(self):
        self.stopped.set()
