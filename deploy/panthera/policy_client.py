"""One outstanding request per client. Cancellation discards the REQ socket."""
import io
from pathlib import PurePosixPath
from posixpath import normpath
import time
from urllib.parse import urlsplit

import msgpack
import numpy as np
import zmq


def _array(value):
    if not isinstance(value, np.ndarray):
        raise TypeError(f'Unsupported wire value {type(value)}')
    buf = io.BytesIO()
    np.save(buf, value, allow_pickle=False)
    return {'__ndarray__': True, 'data': buf.getvalue()}


def local_endpoint(endpoint):
    parsed = urlsplit(endpoint)
    return parsed.scheme == 'ipc' or parsed.hostname in ('localhost', '127.0.0.1', '::1')


def _same_checkpoint(expected, reported):
    # The remote path belongs to the server, including over an SSH tunnel.
    # Normalize lexically without consulting the client's filesystem.
    if not expected or not isinstance(reported, str) or not reported.strip():
        return False
    left, right = (PurePosixPath(normpath(path)) for path in (expected, reported))
    if left == right:
        return True
    containers = {'checkpoint', 'checkpoints', 'ckpts', 'weights', 'hf_ckpt'}
    width = 3 if left.parent.name in containers else 2
    suffix = left.parts[-width:]
    return (len(suffix) == width and suffix[0] not in containers
            and suffix[0] not in (left.anchor, '..') and suffix == right.parts[-width:])


class PolicyClient:
    def __init__(self, config):
        self.config = config
        self.compress = config.compress if config.compress is not None else not local_endpoint(config.endpoint)
        self.context = zmq.Context()
        self.sequence = 0
        self.pending = None
        self._connect()
        try:
            self.status = self.get_status(config.policy_timeout_s)
            if (self.status.get('status') != 'ready' or self.status.get('model') != config.model
                    or not _same_checkpoint(config.checkpoint, self.status.get('checkpoint_dir'))):
                raise ValueError(f'Unexpected policy identity: {self.status}')
        except BaseException:
            self.close()
            raise

    def _connect(self):
        self.socket = self.context.socket(zmq.REQ)
        self.socket.linger = 0
        self.socket.connect(self.config.endpoint)
        self.poller = zmq.Poller()
        self.poller.register(self.socket, zmq.POLLIN)

    def _send(self, endpoint, data, timeout):
        if self.pending is not None:
            raise RuntimeError('A policy request is already pending')
        self.sequence += 1
        self.socket.send(msgpack.packb(dict(endpoint=endpoint, data=data), default=_array,
                                       use_bin_type=True), flags=zmq.NOBLOCK)
        self.pending = self.sequence
        self.deadline = time.monotonic() + timeout
        return self.sequence

    def poll(self):
        if self.pending is None:
            return None
        if self.socket not in dict(self.poller.poll(0)):
            if time.monotonic() >= self.deadline:
                self.cancel_pending()
                raise TimeoutError('Policy request timed out')
            return None
        reply = msgpack.unpackb(self.socket.recv(zmq.NOBLOCK), raw=False)
        reply['request_id'], self.pending = self.pending, None
        if 'error' in reply:
            raise RuntimeError(reply['error'])
        if 'action_data' in reply:
            reply['actions'] = np.load(io.BytesIO(reply.pop('action_data')), allow_pickle=False)
        return reply

    def _wait(self):
        while True:
            self.poller.poll(max(1, int(1000 * (self.deadline - time.monotonic()))))
            reply = self.poll()
            if reply is not None:
                return reply

    def get_status(self, timeout_s):
        self._send('get_status', {}, timeout_s)
        return self._wait()

    def submit(self, obs, *, rtc=None, seed=None):
        fields = dict(obs)
        if self.compress:
            import cv2
            for key in ('cam_high', 'cam_left_wrist'):
                if key in fields:
                    ok, jpg = cv2.imencode('.jpg', fields[key], [cv2.IMWRITE_JPEG_QUALITY, 95])
                    if not ok:
                        raise ValueError(f'JPEG encoding failed for {key}')
                    fields[key] = {'__jpeg__': True, 'data': jpg.tobytes()}
        payload = msgpack.packb(fields, default=_array, use_bin_type=True)
        return self._send('predict_action', dict(obs_data=payload, rtc=rtc, seed=seed),
                          self.config.policy_timeout_s)

    def warmup(self, dummy_obs, runs=2, *, rtc=None):
        """Prime each inference path, then measure the configured steady-state path."""
        def predict(options):
            self.submit(dummy_obs, rtc=options, seed=0)
            actions = self._wait()['actions']
            if actions.ndim != 2 or actions.shape[1] != 7 or not len(actions) or not np.isfinite(actions).all():
                raise ValueError(f'Invalid Panthera warmup prediction: {actions.shape}')
            return len(actions)

        self.action_horizon = predict(None)
        if rtc is not None:
            if len(rtc['actions']) != self.action_horizon:
                raise ValueError(f'RTC warmup horizon differs from policy horizon {self.action_horizon}')
            predict(rtc)
        samples = []
        for _ in range(runs):
            start = time.monotonic()
            predict(rtc)
            samples.append(time.monotonic() - start)
        return samples

    def cancel_pending(self):
        if self.pending is not None:
            self.socket.close()
            self.pending = None
            self._connect()

    def close(self):
        self.socket.close()
        self.context.term()
