"""Request-local RNG and dtype behavior on the native predict_action endpoint."""
import io

import numpy as np
import pytest
import torch

from fluxvla.engines.runners.serving.serializers import ObsSerializer
from fluxvla.engines.runners.serving.zmq_server import create_server


class _Policy(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))

    def predict_action(self, states, noise=None):
        assert states.dtype == self.weight.dtype
        return torch.randn_like(states) if noise is None else noise


@pytest.mark.parametrize('model_dtype', [None, torch.bfloat16])
def test_seeded_prediction_preserves_rng_and_explicit_noise(model_dtype):
    def dataset(obs):
        return {'states': torch.from_numpy(obs['qpos']).unsqueeze(0)}

    def denormalize(item):
        assert item['model_state'].dtype == (model_dtype or torch.float32)
        assert item['action'].dtype == np.float32
        return item['action']

    server = create_server(_Policy(), dataset=dataset, denormalize_action=denormalize,
                           device='cpu', host='127.0.0.1', port=0,
                           mixed_precision_dtype=torch.float32, model_dtype=model_dtype)
    try:
        predict = server._endpoints['predict_action'].handler
        obs = dict(qpos=np.zeros(7, dtype=np.float32), rng_seed=np.array(7))

        def request():
            encoded = ObsSerializer.to_bytes(obs, compress=False)
            reply = predict(obs_data=encoded)
            return np.load(io.BytesIO(reply['action_data']), allow_pickle=False)

        previous_rng = torch.get_rng_state()
        first = request()
        np.testing.assert_array_equal(first, request())
        assert torch.equal(torch.get_rng_state(), previous_rng)
        obs['noise'] = np.arange(7, dtype=np.float32)[None]
        np.testing.assert_array_equal(request(), obs['noise'])
        del obs['noise'], obs['rng_seed']
        with torch.random.fork_rng(devices=[]):
            request()
            assert not torch.equal(torch.get_rng_state(), previous_rng)
    finally:
        server.socket.close(linger=0)
        server.context.term()
