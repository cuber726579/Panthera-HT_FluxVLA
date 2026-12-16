"""Locked single-row state shared by the child and its parent."""
from contextlib import contextmanager, suppress
import multiprocessing as mp
from multiprocessing.shared_memory import SharedMemory
import signal

import numpy as np

from deploy.core.types import ControlHealth, ControlSnapshot, RobotSpec

Health = ControlHealth


def state_dtype(spec):
    n, d = spec.arm_dof, spec.total_dof
    return np.dtype([
        ('measured', 'f8', (d,)), ('last_target', 'f8', (d,)), ('velocity', 'f8', (n,)),
        ('cursor', 'i8'), ('tick_ns', 'i8'), ('remaining', 'i8'), ('resync', '?'), ('health', 'i4'),
        ('reason', 'S512'), ('control_mode', 'U16'), ('leader_measured', 'f8', (d,)),
        ('leader_target', 'f8', (d,)), ('segment_id', 'i8'), ('hold_reason', 'U48'), ('step', 'i8')])


class SharedStateBuffer:
    def __init__(self, spec=RobotSpec(), lock=None, name=None):
        self.dtype = state_dtype(spec)
        self.lock = lock if lock is not None else mp.get_context('spawn').Lock()
        self.memory = SharedMemory(name=name, create=name is None, size=self.dtype.itemsize)
        self.state = np.ndarray((), dtype=self.dtype, buffer=self.memory.buf)
        if name is None:
            self.state[...] = np.zeros((), dtype=self.dtype)

    def read(self) -> ControlSnapshot:
        with self.lock:
            row = self.state.copy()
        return {k: row[k] for k in self.dtype.names}

    def write(self, snapshot):
        with self.lock:
            for key, value in snapshot.items():
                self.state[key] = value

    def close(self, unlink=False):
        self.memory.close()
        if unlink:
            with suppress(FileNotFoundError):
                self.memory.unlink()


@contextmanager
def protected_cleanup():
    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)
