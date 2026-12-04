"""Nonblocking operator input. Only evdev can observe physical key releases."""
from collections import deque
from contextlib import contextmanager, suppress
import os
import select
import sys
import termios
import tty

LABELS = {'s': 'end_success', 'f': 'end_fail', 'd': 'discard', 'q': 'quit'}


class InputTrigger:
    def start(self):
        pass

    def close(self):
        pass

    def poll(self, step, mode):
        return None

    @contextmanager
    def paused(self):
        self.close()
        try:
            yield
        finally:
            self.start()


class KeyboardTrigger(InputTrigger):
    def __init__(self, config, stream=None):
        self.stream = sys.stdin if stream is None else stream
        self.key = ' ' if config.trigger_key == 'space' else config.trigger_key
        self.saved = None

    def start(self):
        if self.stream.isatty() and self.saved is None:
            fd = self.stream.fileno()
            self.saved = termios.tcgetattr(fd)
            tty.setcbreak(fd)

    def close(self):
        if self.saved is not None:
            termios.tcsetattr(self.stream.fileno(), termios.TCSADRAIN, self.saved)
            self.saved = None

    def poll(self, step, mode):
        if self.saved is not None and select.select([self.stream], [], [], 0)[0]:
            key = os.read(self.stream.fileno(), 1).decode(errors='ignore')
            if key == self.key:
                return 'handback' if mode in ('HUMAN', 'ALIGNING', 'ARMED') else 'takeover'
            return LABELS.get(key)


class EvdevTrigger(InputTrigger):
    def __init__(self, config):
        self.config = config
        self.device = None
        self.pending = deque()

    def start(self):
        try:
            import evdev
            key = self.config.trigger_key.upper()
            self.code = evdev.ecodes.ecodes[key if key.startswith(('KEY_', 'BTN_')) else 'KEY_' + key]
            self.device = evdev.InputDevice(self.config.trigger_device)
            self.device.grab()
        except (ImportError, OSError, KeyError) as exc:
            self.close()
            raise RuntimeError(f'Cannot grab pedal {self.config.trigger_device}: {exc}. Check evdev, trigger_key, '
                               'udev MODE="0660", GROUP="plugdev" and device ownership.') from exc

    def poll(self, step, mode):
        with suppress(BlockingIOError):
            for event in self.device.read():
                if event.type == 1 and event.code == self.code and event.value in (0, 1):
                    self.pending.append(event.value)
        while self.pending:
            down = self.pending.popleft()
            if self.config.trigger_mode == 'hold':
                return 'takeover' if down else 'handback'
            if down:
                return 'handback' if mode in ('HUMAN', 'ALIGNING', 'ARMED') else 'takeover'

    def close(self):
        self.pending.clear()
        if self.device:
            self.device.close()  # Closing the descriptor also releases the exclusive grab.
            self.device = None


class ScriptedTrigger(InputTrigger):
    """Emit (episode step, event) entries in order; a step reset starts the next episode."""
    def __init__(self, events):
        self.events = deque(events)

    def poll(self, step, mode):
        if self.events and step >= self.events[0][0]:
            return self.events.popleft()[1]


def make_trigger(config):
    if config.trigger_backend == 'evdev':
        return EvdevTrigger(config)
    if config.trigger_backend == 'keyboard':
        return KeyboardTrigger(config)
    return InputTrigger()
