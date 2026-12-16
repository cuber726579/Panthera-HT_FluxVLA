"""One outstanding request per client. Cancellation discards the REQ socket."""
import io
import math
from multiprocessing import resource_tracker
from multiprocessing.shared_memory import SharedMemory
import os
from pathlib import PurePosixPath
from posixpath import normpath
import time
from urllib.parse import urlsplit
import uuid
import weakref

import msgpack
import numpy as np
import zmq

from .types import CAMERA_KEYS


def _array(value):
    if not isinstance(value, np.ndarray):
        raise TypeError(f'Unsupported wire value {type(value)}')
    if value.dtype.hasobject:
        raise ValueError('Object arrays cannot be sent over the wire')
    arr = np.ascontiguousarray(value)
    try:
        data = memoryview(arr).cast('B')
    except (TypeError, ValueError):
        # Empty dimensions and some NumPy dtypes need a flat byte view.
        data = memoryview(arr.reshape(-1).view(np.uint8))
    descriptor = {'__raw_ndarray__': True, 'dtype': arr.dtype.str, 'shape': value.shape,
                  'data': data}
    if arr.dtype.fields is not None:
        descriptor['descr'] = arr.dtype.descr
    return descriptor


def _record_fields(fields):
    # Msgpack unpacks NumPy's (title, name) tuples as lists, including nested fields.
    return [(tuple(name) if isinstance(name, list) else name,
             _record_fields(fmt) if isinstance(fmt, list) else fmt, *shape)
            for name, fmt, *shape in fields]


def _raw_array(obj):
    dtype = (np.lib.format.descr_to_dtype(_record_fields(obj['descr']))
             if 'descr' in obj else np.dtype(obj['dtype']))
    if dtype.hasobject:
        raise ValueError('Object arrays cannot be received over the wire')
    if dtype.itemsize == 0:
        return np.ndarray(obj['shape'], dtype=dtype, buffer=obj['data'])
    return np.frombuffer(obj['data'], dtype=dtype).reshape(obj['shape'])


def _decode_array(obj):
    return _raw_array(obj) if '__raw_ndarray__' in obj else obj


def _large_arrays(value):
    if isinstance(value, np.ndarray):
        if value.nbytes >= 65536 and not value.dtype.hasobject and value.dtype.fields is None:
            yield value
    elif isinstance(value, (dict, list, tuple)):
        for item in value.values() if isinstance(value, dict) else value:
            yield from _large_arrays(item)


def _aligned_size(nbytes):
    return (nbytes + 63) // 64 * 64


def _release_arena(shm):
    try:
        shm.close()
    finally:
        try:
            shm.unlink()
        except FileNotFoundError:
            pass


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
    action_dim = 7

    def __init__(self, config, image_keys=CAMERA_KEYS, action_dim=7):
        self.image_keys, self.action_dim = tuple(image_keys), action_dim
        self.config = config
        self.compress = config.compress if config.compress is not None else not local_endpoint(config.endpoint)
        self._shm = None
        self._shm_cleanup = None
        self.context = zmq.Context()
        self.sequence = 0
        self._last_reply = 0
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
        endpoint = self.config.endpoint
        self.socket.connect(endpoint)
        self._shm_endpoint = endpoint if os.name == 'posix' and urlsplit(endpoint).scheme == 'ipc' else None
        self.poller = zmq.Poller()
        self.poller.register(self.socket, zmq.POLLIN)

    def _shm_encoder(self, fields, rtc):
        arrays = {id(arr): arr for arr in _large_arrays((fields, rtc))}
        if not arrays:
            return _array
        capacity = sum(_aligned_size(arr.nbytes) for arr in arrays.values())
        # Two unanswered cancellations can leave even the next slot in use.
        if (self._shm is None or self._shm.size < 2 * capacity
                or self.sequence - self._last_reply >= 2):
            # Related processes can share one resource tracker. Identify its pipe
            # so a pre-3.13 reader can preserve the creator's registration.
            tracker_id = os.fstat(resource_tracker.getfd()).st_ino or -os.getpid()
            name = f'p05_{tracker_id:x}_{uuid.uuid4().hex[:8]}'
            shm = SharedMemory(name=name, create=True, size=2 * capacity)
            cleanup = weakref.finalize(self, _release_arena, shm)
            if self._shm_cleanup is not None:
                self._shm_cleanup()
            self._shm, self._shm_cleanup = shm, cleanup

        slot = (self.sequence + 1) % 2  # The request ID assigned by _send.
        offset = slot * (self._shm.size // 2)
        descriptors = {}
        for key, arr in arrays.items():
            np.ndarray(arr.shape, dtype=arr.dtype, buffer=self._shm.buf, offset=offset)[...] = arr
            descriptors[key] = dict(__shm_ndarray__=True, name=self._shm.name, offset=offset,
                                    nbytes=arr.nbytes, dtype=arr.dtype.str, shape=arr.shape)
            offset += _aligned_size(arr.nbytes)

        def encode(value):
            descriptor = descriptors.get(id(value))
            return _array(value) if descriptor is None else descriptor

        return encode

    def _send(self, endpoint, data, timeout, *, array_encoder=_array):
        if self.pending is not None:
            raise RuntimeError('A policy request is already pending')
        self.socket.send(msgpack.packb(dict(endpoint=endpoint, data=data), default=array_encoder,
                                       use_bin_type=True), flags=zmq.NOBLOCK)
        self.sequence += 1
        self.pending = self.sequence
        self.deadline = time.monotonic() + timeout
        return self.sequence

    def poll(self, timeout_s: float = 0.0):
        if self.pending is None:
            return None
        deadline = getattr(self, 'deadline', None)
        timeout_ms = 0
        if timeout_s > 0:
            wait_s = float(timeout_s)
            if deadline is not None:
                wait_s = min(wait_s, max(0.0, deadline - time.monotonic()))
            timeout_ms = max(0, math.ceil(wait_s * 1000.0))
        if self.socket not in dict(self.poller.poll(timeout_ms)):
            if deadline is not None and time.monotonic() >= deadline:
                self.cancel_pending()
                raise TimeoutError('Policy request timed out')
            return None
        raw = self.socket.recv(zmq.NOBLOCK)
        request_id, self.pending = self.pending, None
        self._last_reply = request_id
        reply = msgpack.unpackb(raw, object_hook=_decode_array, raw=False)
        if isinstance(reply, np.ndarray):
            reply = {'actions': reply}
        reply['request_id'] = request_id
        if 'error' in reply:
            raise RuntimeError(reply['error'])
        if 'action_data' in reply:
            reply['actions'] = np.load(io.BytesIO(reply.pop('action_data')), allow_pickle=False)
        elif 'action_raw' in reply:
            actions = reply.pop('action_raw')
            reply['actions'] = _raw_array(actions) if isinstance(actions, dict) else actions
        return reply

    def _wait(self):
        while True:
            reply = self.poll(max(0.0, self.deadline - time.monotonic()))
            if reply is not None:
                return reply

    def get_status(self, timeout_s):
        self._send('get_status', {}, timeout_s)
        return self._wait()

    def submit(self, obs, *, rtc=None, seed=None, reuse_prefill: bool = False, reuse_vision: bool = False):
        if self.pending is not None:
            raise RuntimeError('A policy request is already pending')
        fields = dict(obs)
        encode = _array
        if self.compress:
            import cv2
            for key in self.image_keys:
                if key in fields:
                    ok, jpg = cv2.imencode('.jpg', fields[key], [cv2.IMWRITE_JPEG_QUALITY, 95])
                    if not ok:
                        raise ValueError(f'JPEG encoding failed for {key}')
                    fields[key] = {'__jpeg__': True, 'data': jpg.tobytes()}
        elif self.config.endpoint == self._shm_endpoint:
            encode = self._shm_encoder(fields, rtc)
        payload = msgpack.packb(fields, default=encode, use_bin_type=True)
        data = dict(obs_data=payload, rtc=rtc, seed=seed)
        if reuse_prefill:
            data['reuse_prefill'] = True
        if reuse_vision:
            data['reuse_vision'] = True
        return self._send('predict_action', data, self.config.policy_timeout_s, array_encoder=encode)

    def warmup(self, dummy_obs, runs=2, *, rtc=None, prefill_interval: int = 1):
        """Prime each inference path, then measure the configured steady-state path."""
        def predict(options, reuse=False):
            self.submit(dummy_obs, rtc=options, seed=0, reuse_prefill=reuse)
            actions = self._wait()['actions']
            if actions.ndim != 2 or actions.shape[1] != self.action_dim or not len(actions) or not np.isfinite(actions).all():
                raise ValueError(f'Invalid policy warmup prediction: {actions.shape}')
            return len(actions)

        self.action_horizon = predict(None)
        if rtc is not None:
            if len(rtc['actions']) != self.action_horizon:
                raise ValueError(f'RTC warmup horizon differs from policy horizon {self.action_horizon}')
            predict(rtc)
        if prefill_interval > 1:
            predict(rtc, reuse=True)
        samples = []
        for index in range(runs):
            start = time.monotonic()
            predict(rtc, reuse=index % prefill_interval != 0)
            samples.append(time.monotonic() - start)
        return samples

    def cancel_pending(self):
        if self.pending is not None:
            self.socket.close()
            self.pending = None
            self._connect()

    def close(self):
        try:
            if getattr(self, 'socket', None) is not None:
                self.socket.close()
            if getattr(self, 'context', None) is not None:
                self.context.term()
        finally:
            if getattr(self, '_shm_cleanup', None) is not None:
                self._shm_cleanup()
                self._shm = self._shm_cleanup = None
