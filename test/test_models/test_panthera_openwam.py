"""Exercise the Panthera 20k checkpoint contract and the native serving pipeline."""

import hashlib
import json
import xml.etree.ElementTree as ET
from functools import partial
from pathlib import Path

import numpy as np
import pytest
import sentencepiece as spm
import torch
from mmengine import Config
from PIL import Image
from safetensors.torch import save_file
from torch import nn

from deploy.panthera.kinematics import PantheraKinematics
from fluxvla.datasets import panthera_openwam
from fluxvla.datasets.panthera_openwam import DenormalizePantheraOpenWAM, PantheraOpenWAMInputs
from fluxvla.engines import build_vla_from_cfg
from fluxvla.engines.runners.serving.policy import build_policy
from fluxvla.models.third_party_models.fastwam.modules.wan_video_text_encoder import WanTextEncoder
from fluxvla.models.third_party_models.fastwam.modules.wan_video_vae import WanVideoVAE38
from fluxvla.models.vlas import fastwam_vla, openwam
from fluxvla.models.vlas.openwam import PantheraOpenWAM, WeightOnlyLinear

ROOT = Path(__file__).resolve().parents[2]
RECIPE = ROOT / 'configs/openwam/panthera_inference.py'
QPOS = np.array([.2, .8, 1., .1, .3, -.4, .7], np.float32)
PROMPT = 'Pick up the pill bottle and place it on the pad.'


def stats_file(path, state=(-2., 2.), action=(-4., 4.)):
    def bounds(pair):
        return dict(min=[pair[0]] * 10, max=[pair[1]] * 10)
    stats = dict(eef=bounds(action), eef_state=bounds(state))
    if path.suffix == '.npy':
        np.save(path, stats)
    else:
        path.write_text(json.dumps(dict(norm_stats=stats)))
    return str(path)


def prompt_cache(path, width=32):
    embed = torch.zeros(1, 512, width, dtype=torch.bfloat16)
    embed[:, [0, 3], 0] = 1
    torch.save({PROMPT: embed, '': torch.zeros_like(embed)}, path)
    return str(path)


def observation():
    return dict(cam_high=np.full((5, 30, 3), [10, 100, 210], np.uint8),
                cam_left_wrist=np.full((12, 4, 3), [48, 23, 22], np.uint8),
                qpos=QPOS.copy(), task_description=PROMPT)


@pytest.fixture
def panthera_urdf(tmp_path):
    robot = ET.Element('robot', name='panthera_test')
    ET.SubElement(robot, 'link', name='base_link')

    def add_joint(name, kind, parent, child, origin, axis=None, limits=None):
        ET.SubElement(robot, 'link', name=child)
        joint = ET.SubElement(robot, 'joint', name=name, type=kind)
        ET.SubElement(joint, 'parent', link=parent)
        ET.SubElement(joint, 'child', link=child)
        ET.SubElement(joint, 'origin', xyz=origin)
        if axis is not None:
            ET.SubElement(joint, 'axis', xyz=axis)
            lower, upper, effort, velocity = limits
            ET.SubElement(joint, 'limit', lower=lower, upper=upper, effort=effort, velocity=velocity)
        return joint

    # Arm joint origins, axes, and limits in base-to-tip order.
    arm = [
        ('0 0 0.0584',        '0 0 1',  ('-2.4', '2.4', '21', '4.2')),
        ('0.018199 0 0.053',  '0 1 0',  ('0', '3.2', '36', '5')),
        ('-0.26 0 0',         '0 -1 0', ('0', '4', '36', '5')),
        ('0.23 0 0.06',       '0 -1 0', ('-1.6', '1.6', '21', '4.2')),
        ('0.07 0 0.036319',   '0 0 -1', ('-1.7', '1.7', '10', '3.7')),
        ('0.02345 0 -0.039',  '1 0 0',  ('-2.5', '2.5', '10', '3.7')),
    ]
    parent = 'base_link'
    for index, (origin, axis, limits) in enumerate(arm, start=1):
        child = f'link{index}'
        add_joint(f'joint{index}', 'revolute', parent, child, origin, axis, limits)
        parent = child
    add_joint('gripper_L_joint', 'prismatic', 'link6', 'gripper_L_link',
              '0.16555 0 0', '0 1 0', ('0', '0.04', '100', '0.1'))
    right = add_joint('gripper_R_joint', 'prismatic', 'link6', 'gripper_R_link',
                      '0.16555 0 0', '0 1 0', ('-0.04', '0', '100', '0.1'))
    ET.SubElement(right, 'mimic', joint='gripper_L_joint', multiplier='-1', offset='0')
    add_joint('tool_joint', 'fixed', 'link6', 'tool_link', '0.165 0 0')
    path = tmp_path / 'panthera_6dof.urdf'
    ET.ElementTree(robot).write(path, encoding='utf-8')
    return path


@pytest.fixture
def joint_urdf(panthera_urdf, monkeypatch):
    # Exercise the real transform constructors using the fixture's checksum.
    digest = hashlib.sha256(panthera_urdf.read_bytes()).hexdigest()
    monkeypatch.setattr(panthera_openwam, 'PantheraKinematics',
                        partial(PantheraKinematics, expected_sha256=digest))
    monkeypatch.delenv('PANTHERA_OPENWAM_URDF', raising=False)
    return panthera_urdf


def test_urdf_validation(panthera_urdf):
    for missing in (None, ''):
        with pytest.raises(ValueError, match='urdf_path'):
            PantheraKinematics(missing)
    with pytest.raises(ValueError, match='SHA-256'):
        PantheraKinematics(panthera_urdf)
    assert PantheraKinematics(panthera_urdf, expected_sha256=None).model.nq == 6


@pytest.mark.parametrize('transform', [PantheraOpenWAMInputs, DenormalizePantheraOpenWAM])
def test_joint_urdf_resolution(transform, tmp_path, joint_urdf, monkeypatch):
    bundle = tmp_path / 'bundle'
    bundle.mkdir()
    stats = stats_file(bundle / 'stats.json')
    options = dict(prompt_cache_path=prompt_cache(bundle / 'prompt.pt')) if transform is PantheraOpenWAMInputs else {}
    with pytest.raises(ValueError, match='Set urdf_path'):
        transform(stats, **options)

    sibling = bundle / 'panthera_6dof.urdf'
    sibling.write_bytes(joint_urdf.read_bytes())
    assert transform(stats, **options).kinematics.model.nq == 6
    sibling.write_bytes(b'invalid')
    monkeypatch.setenv('PANTHERA_OPENWAM_URDF', str(joint_urdf))
    assert transform(stats, **options).kinematics.model.nq == 6
    monkeypatch.setenv('PANTHERA_OPENWAM_URDF', str(sibling))
    assert transform(stats, urdf_path=joint_urdf, **options).kinematics.model.nq == 6


def test_fk_ik(panthera_urdf):
    digest = hashlib.sha256(panthera_urdf.read_bytes()).hexdigest()
    kin = PantheraKinematics(panthera_urdf, expected_sha256=digest)
    assert list(kin.model.names)[1:] == [f'joint{i}' for i in range(1, 7)]
    np.testing.assert_allclose(kin.lower, [-2.4, 0., 0., -1.6, -1.7, -2.5])
    np.testing.assert_allclose(kin.upper, [2.4, 3.14, 4., 1.6, 1.7, 2.5])
    np.testing.assert_allclose(kin.fk(np.zeros(7)), [.246649, 0, .168719, 1, 0, 0, 0, 1, 0, 0], atol=1e-6)
    for q in (QPOS, [-1.1, 1.8, .6, -.4, .6, 1.2, 0.], [1., .4, 1.5, .2, -.3, -.4, 1.]):
        target = kin.fk(q)
        assert target.shape == (10,) and target.dtype == np.float32
        seed = np.array(q) + [.05, -.07, .08, .09, -.1, .11, .2]
        solved = kin.ik(target, seed)
        actual = kin.fk(solved)
        assert np.linalg.norm(actual[:3] - target[:3]) <= 5e-4
        np.testing.assert_allclose(actual[3:9], target[3:9], atol=3e-3)
        assert actual[9] == target[9]
        assert np.all(kin.lower <= solved[:6]) and np.all(solved[:6] <= kin.upper)
    # A reachable target inside the loose acceptance tolerance still gets refined.
    target = kin.fk(QPOS)
    target[0] += 2e-4
    assert np.linalg.norm(kin.fk(kin.ik(target, QPOS))[:3] - target[:3]) < 2e-7
    for invalid in ([100., 0., 0.], [np.nan, 0., 0.]):
        target = kin.fk(QPOS)
        target[:3] = invalid
        target[9] = 0.
        np.testing.assert_array_equal(kin.ik(target, QPOS), QPOS)
    target = kin.fk(QPOS)
    target[6:9] = target[3:6]
    target[9] = 1.
    np.testing.assert_array_equal(kin.ik(target, QPOS), QPOS)


def test_ik_near_half_turn(panthera_urdf):
    digest = hashlib.sha256(panthera_urdf.read_bytes()).hexdigest()
    kin = PantheraKinematics(panthera_urdf, expected_sha256=digest)
    goal = np.array([1., .5, 1.5, .5, -.4, 2., .3])
    target = kin.fk(goal)
    data = kin.model.createData()

    def rotation(q):
        kin.pin.framesForwardKinematics(kin.model, data, q[:6])
        return data.oMf[kin.tool].rotation.copy()

    desired = rotation(goal)
    assert np.linalg.norm(kin.pin.log3(rotation(QPOS).T @ desired)) > 3.
    solved = kin.ik(target, QPOS)
    # The near-pi turn can converge to a different valid joint configuration.
    assert np.linalg.norm(kin.fk(solved)[:3] - target[:3]) <= 5e-4
    assert np.linalg.norm(kin.pin.log3(rotation(solved).T @ desired)) <= 3e-3
    assert np.all(kin.lower <= solved[:6]) and np.all(solved[:6] <= kin.upper)
    assert solved[6] == target[9]


@pytest.mark.parametrize('ext,keys', [('npy', ('cam_high', 'cam_left_wrist')),
                                      ('json', ('image', 'wrist_image')),
                                      ('json', ('front', 'wrist_left'))])
def test_input_mosaic_statistics_and_prompt(tmp_path, ext, keys):
    stats = stats_file(tmp_path / f'stats.{ext}')
    ds = PantheraOpenWAMInputs(stats, prompt_cache(tmp_path / 'cache.pt', 4096), input_state_space='eef')
    rng = np.random.default_rng(3)
    high = rng.integers(0, 256, size=(7, 35, 3), dtype=np.uint8)
    left = rng.integers(0, 256, size=(40, 8, 3), dtype=np.uint8)
    obs = {keys[0]: high, keys[1]: left, 'task_description': PROMPT,
           'state': np.array([3., -2., 1., .1, .2, .3, -.4, -.5, -.6, .8], np.float32)}
    batch = ds(obs)
    expected = np.zeros((384, 320, 3), np.uint8)
    expected[:256] = Image.fromarray(high).resize((320, 256), Image.Resampling.BILINEAR)
    expected[256:, :160] = Image.fromarray(left).resize((160, 128), Image.Resampling.BILINEAR)
    expected = torch.from_numpy(expected).permute(2, 0, 1)[None].to(torch.bfloat16) * (2 / 255) - 1
    torch.testing.assert_close(batch['image'], expected, rtol=0, atol=0)
    assert torch.equal(batch['active_mask'], torch.arange(80) < 10)
    state = batch['proprio'][0]
    torch.testing.assert_close(state[3:9], torch.from_numpy(obs['state'][3:9]), rtol=0, atol=0)
    torch.testing.assert_close(state[[0, 1, 2, 9]], torch.tensor([1., -1., .5, .4]))
    assert not state[10:].any()
    assert batch['prompt_embeds'].shape == (1, 512, 4096)
    assert batch['prompt_embeds'].dtype == torch.bfloat16
    assert torch.equal(batch['lang_masks'], torch.arange(512)[None] < 4)
    obs['task_description'] = ''
    for key in ('cam_right_wrist', 'wrist_right'):
        right = ds({**obs, key: np.full((20, 3, 3), 255, np.uint8)})
        assert (right['image'][0, :, 256:, 160:] == 1).all()
        assert not right['lang_masks'].any()
    for key, camera in zip(keys, ('cam_high', 'cam_left_wrist')):
        with pytest.raises(ValueError, match=f'Missing Panthera camera {camera}'):
            ds({k: v for k, v in obs.items() if k != key})
    with pytest.raises(KeyError, match='prompt cache'):
        ds({**obs, 'task_description': PROMPT + ' '})
    actions = batch['proprio'].repeat(3, 1)
    actions[:, 9] = torch.tensor([-.5, .125, .5])
    output = DenormalizePantheraOpenWAM(stats, output_space='eef')(dict(action=actions))
    assert output.shape == (3, 10) and output.dtype == np.float32
    np.testing.assert_allclose(output[:, :3], np.tile([4., -4., 2.], (3, 1)))
    np.testing.assert_array_equal(output[:, 3:9], np.tile(obs['state'][3:9], (3, 1)))
    np.testing.assert_array_equal(output[:, 9], [0., .5, 1.])


def make_tokenizer(tmp_path):
    corpus = tmp_path / 'prompts.txt'
    corpus.write_text(('pick & place the pill bottle\n' + PROMPT + '\n') * 4)
    spm.SentencePieceTrainer.train(input=str(corpus), model_prefix=str(tmp_path / 'spiece'),
                                   vocab_size=64, hard_vocab_limit=False, eos_id=1, pad_id=0,
                                   unk_id=2, bos_id=-1)
    return str(tmp_path / 'spiece.model')


def test_state_falls_back_to_action_stats(tmp_path):
    path = tmp_path / 'stats.npy'
    np.save(path, dict(eef=dict(min=[-2.] * 10, max=[2.] * 10)))
    ds = PantheraOpenWAMInputs(path, prompt_cache(tmp_path / 'prompt.pt'), input_state_space='eef')
    obs = dict(observation(), state=np.ones(10, dtype=np.float32))
    state = ds(obs)['proprio'][0]
    torch.testing.assert_close(state[[0, 1, 2, 9]], torch.full((4,), .5))
    torch.testing.assert_close(state[3:9], torch.ones(6))


def test_joint_input_and_tokenizer(tmp_path, joint_urdf):
    ds = PantheraOpenWAMInputs(stats_file(tmp_path / 'stats.npy'), tokenizer_path=make_tokenizer(tmp_path),
                               urdf_path=joint_urdf)
    obs = dict(observation(), task_description='pick  &amp;amp;  place the pill bottle')
    batch = ds(obs)
    eef = ds.kinematics.fk(QPOS)
    expected = eef.copy()
    expected[[0, 1, 2, 9]] *= .5
    np.testing.assert_allclose(batch['proprio'][0, :10], expected, atol=2e-7)
    ids = ds.tokenizer.encode('pick & place the pill bottle') + [ds.tokenizer.eos_id()]
    assert batch['lang_tokens'][batch['lang_masks']].tolist() == ids
    assert (batch['lang_tokens'][~batch['lang_masks']] == ds.tokenizer.pad_id()).all()
    long = ds(dict(obs, task_description='pick ' * 1024))
    assert long['lang_masks'].sum() == 512 and long['lang_tokens'][0, -1] == ds.tokenizer.eos_id()


def test_joint_chunk_chains_ik_and_holds_the_last_accepted_pose(tmp_path, joint_urdf):
    decode = DenormalizePantheraOpenWAM(stats_file(tmp_path / 'stats.json', action=(-1., 1.)))
    goal = QPOS + np.array([.1, .06, -.1, .09, -.2, .04, -.3])
    next_goal = goal + .02
    kin = decode.kinematics
    actions = np.zeros((1, 4, 80), np.float32)
    actions[0, :, :10] = [kin.fk(goal), kin.fk(QPOS), kin.fk(QPOS), kin.fk(next_goal)]
    actions[0, 1, :3] = 100.
    actions[0, 2, 3:9] = 0.
    joints = decode(dict(action=actions, state=QPOS))
    assert joints.shape == (4, 7) and joints.dtype == np.float32
    np.testing.assert_allclose(kin.fk(joints[0]), actions[0, 0, :10], atol=3e-3)
    np.testing.assert_array_equal(joints[1:3], np.tile(joints[0], (2, 1)))
    np.testing.assert_allclose(joints[3], kin.ik(actions[0, 3, :10], joints[2]), atol=1e-6)
    np.testing.assert_allclose(kin.fk(joints[3]), actions[0, 3, :10], atol=3e-3)


def test_production_architecture_and_recipe(tmp_path, monkeypatch):
    for name, value in [('DIR', tmp_path), ('TOKENIZER', tmp_path / 'spiece.model'),
                        ('PROMPT_CACHE', tmp_path / 'prompts.pt'), ('DIT_QUANT', 'int8'),
                        ('URDF', tmp_path / 'external.urdf')]:
        monkeypatch.setenv('PANTHERA_OPENWAM_' + name, str(value))
    cfg = Config.fromfile(RECIPE)
    assert cfg.themis.server.ckpt_path == str(tmp_path / 'checkpoint_deploy_bf16.safetensors')
    assert cfg.inference.dataset.tokenizer_path == str(tmp_path / 'spiece.model')
    assert cfg.inference.dataset.prompt_cache_path == str(tmp_path / 'prompts.pt')
    assert cfg.inference.dataset.urdf_path == cfg.inference.denormalize_action.urdf_path == str(tmp_path / 'external.urdf')
    model = build_vla_from_cfg(cfg.inference_model)
    head = model.vla_head
    assert isinstance(model, PantheraOpenWAM) and isinstance(head, openwam.OpenWAMHead)
    assert (model.action_horizon, model.frame_window_size, model.denoising_steps) == (32, 9, 10)
    assert head.video_inference_scheduler.shift == 5 and model.dit_quant == 'int8'
    assert cfg.themis.server.dataset_section == 'inference'
    assert len(model.state_dict()) == 1739 and all(p.is_meta for p in model.parameters())
    assert head.action_expert.freqs.device.type == 'cpu'
    assert all(scale.device.type == 'cpu' for scale in model.vlm_backbone.vae.scale)
    assert model.vlm_backbone.text_encoder is None and model.vlm_backbone.vae.model.decoder is None
    # Exercise strict assignment for every production shape without allocating 12 GB.
    scalar = torch.zeros((), dtype=torch.bfloat16)
    native = {native_name(k): scalar.expand(v.shape) for k, v in model.state_dict().items()}
    result = model.load_state_dict(native)
    assert not result.missing_keys and not result.unexpected_keys
    assert all(p.data_ptr() == scalar.data_ptr() for p in model.parameters())


@pytest.fixture
def tiny_recipe(monkeypatch, joint_urdf):
    # Keep real Wan encoder/DiT/UMT5 code paths, reducing only their widths/depths.
    def tiny_vae(with_decoder):
        vae = WanVideoVAE38(dim=4, with_decoder=False)
        vae.model.dec_dim = 4
        if with_decoder:
            vae.model.decoder = vae.model.build_decoder()
        return vae

    def tiny_text():
        return WanTextEncoder(vocab=64, dim=32, dim_attn=32, dim_ffn=64, num_heads=2, num_layers=1)

    monkeypatch.setattr(fastwam_vla, 'WanVideoVAE38', tiny_vae)
    monkeypatch.setattr(openwam, 'WanTextEncoder', tiny_text)
    monkeypatch.setenv('PANTHERA_OPENWAM_DIR', str(joint_urdf.parent))
    monkeypatch.delenv('PANTHERA_OPENWAM_TOKENIZER', raising=False)
    cfg = Config.fromfile(RECIPE)
    model = cfg.inference_model
    for expert in (model.vla_head.video_dit_config, model.vla_head.action_dit_config):
        expert.update(num_layers=1, hidden_dim=32, ffn_dim=64, num_heads=1, attn_head_dim=32,
                      text_dim=32, freq_dim=16)
    model.update(denoising_steps=2, dit_quant='none')
    return cfg


def native_name(name):
    if name.startswith('vla_head.mot.mixtures.action.'):
        parts = name.removeprefix('vla_head.mot.mixtures.action.').split('.')
        if parts[0] == 'blocks' and parts[2] == 'norm3':
            parts[2] = 'context_attn_norm'
        parts[0] = {'head': 'action_decoder',
                    'time_embedding': 'time_embedding.mlp',
                    'time_projection': 'time_projection.proj'}.get(parts[0], parts[0])
        return 'action_backbone.' + '.'.join(parts)
    for src, dst in [('vla_head.proprio_encoder.', 'proprio_encoder.'),
                     ('vla_head.mot.mixtures.video.', 'video_backbone.dit.'),
                     ('vlm_backbone.vae.', 'video_backbone.vae.'),
                     ('vlm_backbone.text_encoder.', 'video_backbone.text_encoder.')]:
        if name.startswith(src):
            return dst + name[len(src):]
    raise AssertionError(name)


def synthetic_state(model, full=False, key_name=native_name):
    if full:
        with torch.device('meta'):
            model.vlm_backbone.text_encoder = openwam.WanTextEncoder()
            model.vlm_backbone.vae.model.decoder = model.vlm_backbone.vae.model.build_decoder()
    gen = torch.Generator().manual_seed(42)
    return {key_name(k):
            (torch.randn(v.shape, generator=gen) * .05).to(torch.bfloat16)
            for k, v in model.state_dict().items()}


@pytest.mark.parametrize('key_name', [
    pytest.param(lambda k: k, id='fluxvla'),
    pytest.param(native_name, id='native'),
    pytest.param(lambda k: k.replace('vla_head.mot.mixtures.action.', 'action_backbone.', 1),
                 id='remapped-action-backbone'),
])
@pytest.mark.parametrize('full', [False, True])
def test_checkpoint_names_optional_modules_and_validation(tiny_recipe, full, key_name):
    model = build_vla_from_cfg(tiny_recipe.inference_model)
    state = synthetic_state(model, full=full, key_name=key_name)
    loaded = build_vla_from_cfg(tiny_recipe.inference_model)
    result = loaded.load_state_dict(state)
    assert not result.missing_keys and not result.unexpected_keys
    assert (loaded.vlm_backbone.text_encoder is not None) == full
    assert (loaded.vlm_backbone.vae.model.decoder is not None) == full
    for k, value in loaded.state_dict().items():
        assert value.data_ptr() == state[key_name(k)].data_ptr()
    bad = key_name('vla_head.proprio_encoder.weight')
    with pytest.raises(RuntimeError, match='size mismatch'):
        loaded.load_state_dict(dict(state, **{bad: state[bad][:1]}))
    with pytest.raises(RuntimeError, match='Missing key'):
        loaded.load_state_dict({k: v for k, v in state.items() if k != bad})
    if full:
        for part in ('text_encoder.', 'vae.model.decoder.'):
            omitted = next(k for k in state if part in k)
            with pytest.raises(RuntimeError, match='Missing key'):
                loaded.load_state_dict({k: v for k, v in state.items() if k != omitted})


def test_mutual_mask_and_inactive_euler_steps(tiny_recipe):
    model = build_vla_from_cfg(tiny_recipe.inference_model)
    model.load_state_dict(synthetic_state(model))
    head = model.vla_head.float().eval()
    mask = head._build_mot_attention_mask(12, 4, 4, 'cpu')
    assert not mask[:4, 4:].any() and mask[4:, :].all() and mask[:4, :4].all()
    active = torch.arange(80) < 10
    frame = torch.zeros(1, 48, 1, 4, 4)
    ctx, mask = torch.ones(1, 2, 32), torch.tensor([[True, False]])
    options = dict(action_horizon=4, video_latent_shape=(48, 3, 4, 4), num_inference_steps=5,
                   active_mask=active, seed=19)
    seen = []
    with head.action_expert.action_encoder.register_forward_pre_hook(
            lambda _, args: seen.append(args[0][..., ~active].clone())):
        action = head.predict_action(frame, ctx, mask, proprio=torch.ones(80), **options)
    grid = torch.linspace(1., 0., 6)
    timesteps = (5 * grid / (1 + 4 * grid) * 1000).tolist()
    for noise, timestep in zip(seen, timesteps):
        torch.testing.assert_close(noise, seen[0] * (timestep / 1000), rtol=0, atol=0)
    assert len(seen) == 5 and not action[..., ~active].any()
    assert torch.equal(action, head.predict_action(frame, ctx, mask, proprio=torch.ones(1, 80), **options))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Requires CUDA FP8 packing')
def test_openwam_cuda_fp8_packing(tiny_recipe):
    model = build_vla_from_cfg(tiny_recipe.inference_model)
    model.dit_quant = 'fp8'
    model.load_state_dict(synthetic_state(model))
    weight = model.vla_head.video_expert.blocks[0].self_attn.q.weight.detach().cuda().float()
    scales = (weight.abs().amax(dim=1) / 448).clamp_min(1e-12)
    packed = (weight / scales[:, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    model.prepare_for_inference('cuda')
    head = model.vla_head
    layer = head.video_expert.blocks[0].self_attn.q
    assert torch.equal(layer.scale, scales)
    assert torch.equal(layer.weight.view(torch.uint8), packed.view(torch.uint8))


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='Requires CUDA device RNG'))])
def test_openwam_seeded_streams(tiny_recipe, monkeypatch, device):
    model = build_vla_from_cfg(tiny_recipe.inference_model)
    model.load_state_dict(synthetic_state(model))
    head = model.vla_head.to(device)
    frame = torch.ones(1, 48, 1, 4, 4, device=device, dtype=torch.bfloat16)
    video = torch.randn((1, 48, 3, 4, 4), generator=torch.Generator('cpu').manual_seed(7),
                        device='cpu', dtype=torch.float32).to(frame)
    video[:, :, :1] = frame
    action = torch.randn((1, 4, 80), generator=torch.Generator(device).manual_seed(7),
                         device=device, dtype=frame.dtype)

    def check_inputs(v, a, *args):
        torch.testing.assert_close(v, video, rtol=0, atol=0)
        torch.testing.assert_close(a, action, rtol=0, atol=0)
        return torch.zeros_like(v), torch.zeros_like(a)

    monkeypatch.setattr(head, '_predict_joint_noise', check_inputs)
    head.predict_action(frame, frame.new_zeros(1, 2, 32), torch.ones(1, 2, device=device, dtype=torch.bool),
                        4, video.shape[1:], 1, proprio=frame.new_ones(80),
                        active_mask=torch.arange(80, device=device) < 10, seed=7)


@pytest.mark.parametrize('mode,packed_dtype', [('fp8', torch.float8_e4m3fn), ('int8', torch.int8)])
def test_weight_only_linear_dtype_round_trip(mode, packed_dtype):
    layer = WeightOnlyLinear(nn.Linear(64, 32), mode)
    weight_bytes = layer.weight.view(torch.uint8).clone()
    scales = layer.scale.clone()
    model = nn.Sequential(layer)
    target = 'cuda' if torch.cuda.is_available() else 'cpu'
    for device, dtype in [(target, torch.bfloat16), ('cpu', torch.float32)]:
        model.to(device=device, dtype=dtype)
        assert layer.weight.dtype == packed_dtype and layer.scale.dtype == torch.float32
        assert layer.bias.dtype == dtype
        assert layer.weight.device.type == layer.scale.device.type == layer.bias.device.type == device
        assert torch.equal(layer.weight.view(torch.uint8).cpu(), weight_bytes)
        assert torch.equal(layer.scale.cpu(), scales)


@pytest.mark.parametrize('mode', ['fp8', 'int8'])
def test_weight_only_linear_per_channel(mode):
    torch.manual_seed(31)
    linear = nn.Linear(64, 32)
    with torch.no_grad():
        linear.weight.mul_(torch.linspace(0, 8, 32)[:, None])
    layer = WeightOnlyLinear(linear, mode)
    x = torch.randn(2, 5, 64)
    x[0, 0] *= 200
    assert layer.weight.element_size() == 1
    assert layer.scale.shape == (32,)
    expected = torch.nn.functional.linear(x, layer.weight.float() * layer.scale[:, None], linear.bias)
    torch.testing.assert_close(layer(x), expected)
    reference = linear(x)
    relative = (layer(x) - reference).norm(dim=-1) / reference.norm(dim=-1)
    assert relative.max() < (.05 if mode == 'fp8' else .01)


@pytest.mark.parametrize('mode,full', [('none', True), ('fp8', False), ('int8', False)])
def test_native_serving_from_safetensors(tiny_recipe, tmp_path, mode, full):
    cfg = tiny_recipe
    cfg.inference_model.dit_quant = mode
    cfg.inference.dataset.norm_stats = stats_file(tmp_path / 'normalization_stats.npy')
    cfg.inference.dataset.prompt_cache_path = prompt_cache(tmp_path / 'prompt_embeds.pt')
    cfg.inference.dataset.tokenizer_path = make_tokenizer(tmp_path) if full else None
    source = build_vla_from_cfg(cfg.inference_model)
    ckpt = tmp_path / 'checkpoint_deploy_bf16.safetensors'
    save_file(synthetic_state(source, full=full), ckpt)
    policy = build_policy(cfg, ckpt, 'cpu', dataset_key='inference', dtype_name='checkpoint')
    head = policy.vla.vla_head
    layer = head.video_expert.blocks[0].ffn[0]
    assert isinstance(layer, nn.Linear if mode == 'none' else WeightOnlyLinear)
    assert isinstance(head.action_expert.blocks[0].ffn[0], nn.Linear)
    obs = observation()
    if full:
        obs['task_description'] = 'pick & place'  # cache miss must exercise the loaded text encoder
    actions, _ = policy.predict_action(obs, seed=91)
    assert actions.shape == (32, 7) and np.isfinite(actions).all() and actions.dtype == np.float32
    # Expose the raw tool-space trajectory to verify the request seed independent of IK holds.
    policy.denormalize_action = DenormalizePantheraOpenWAM(cfg.inference.dataset.norm_stats, output_space='eef')
    eef, _ = policy.predict_action(obs, seed=91)
    np.testing.assert_array_equal(eef, policy.predict_action(dict(obs, rng_seed=91))[0])
    assert not np.array_equal(eef, policy.predict_action(obs, seed=92)[0])
    previous = obs['qpos']
    for actual, target in zip(actions, eef):
        previous = policy.dataset.kinematics.ik(target, previous)
        np.testing.assert_allclose(actual, previous, atol=1e-6)


def test_panthera_client_receives_the_native_joint_chunk(tiny_recipe, tmp_path):
    import threading
    from contextlib import closing

    import zmq

    from deploy.panthera.config import PolicyEndpointConfig
    from deploy.panthera.policy_client import PolicyClient
    from deploy.tests.loopback import inproc_transport
    from fluxvla.engines.runners.serving.zmq_server import create_policy_server

    cfg = tiny_recipe
    cfg.inference.dataset.norm_stats = stats_file(tmp_path / 'stats.npy')
    cfg.inference.dataset.prompt_cache_path = prompt_cache(tmp_path / 'prompt_embeds.pt')
    ckpt = tmp_path / 'model.safetensors'
    save_file(synthetic_state(build_vla_from_cfg(cfg.inference_model)), ckpt)
    policy = build_policy(cfg, ckpt, 'cpu')
    obs = observation()
    expected, _ = policy.predict_action(obs, seed=17)
    with inproc_transport(remap=True):
        server = create_policy_server(policy, '127.0.0.1', 0)
        endpoint = server.socket.getsockopt_string(zmq.LAST_ENDPOINT)
        thread = threading.Thread(target=server.run)
        thread.start()
        try:
            profile = PolicyEndpointConfig(endpoint=endpoint, model='PantheraOpenWAM',
                                           checkpoint=str(ckpt), compress=False, policy_timeout_s=10)
            with closing(PolicyClient(profile)) as client:
                client.submit(obs, seed=17)
                np.testing.assert_array_equal(client._wait()['actions'], expected)
        finally:
            server.close()
            thread.join()


def test_model_cached_prompt_without_mask_and_default_seed(tiny_recipe, tmp_path, monkeypatch):
    model = build_vla_from_cfg(tiny_recipe.inference_model)
    model.load_state_dict(synthetic_state(model))
    model.eval()
    batch = PantheraOpenWAMInputs(stats_file(tmp_path / 'stats.npy'),
                                  prompt_cache(tmp_path / 'cache.pt'))(observation())
    explicit = model.predict_action(**batch, seed=71)
    del batch['lang_masks']
    seeds = []

    def draw_seed(bits):
        seeds.append(bits)
        return 71

    monkeypatch.setattr(openwam.secrets, 'randbits', draw_seed)
    torch.testing.assert_close(model.predict_action(**batch), explicit, rtol=0, atol=0)
    assert seeds == [63]


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Requires CUDA quantized GEMM')
@pytest.mark.parametrize('mode,bias_dtype', [('fp8', torch.bfloat16), ('fp8', torch.float32), ('int8', torch.bfloat16)])
def test_cuda_quantized_gemm(mode, bias_dtype, monkeypatch):
    if mode == 'fp8' and torch.cuda.get_device_capability()[0] not in (9, 10, 12):
        pytest.skip('FP8 fast path requires SM90, SM100 or SM120')
    # The INT8 kernel also supports output widths divisible by 8 but not 16.
    width = 64 if mode == 'fp8' else 72
    linear = nn.Linear(128, width, dtype=torch.bfloat16, device='cuda')
    x = torch.randn(2, 32, 128, dtype=torch.bfloat16, device='cuda')
    x[0, 0] *= 200
    layer = WeightOnlyLinear(linear, mode).to(dtype=bias_dtype)
    assert layer.bias.dtype == bias_dtype
    op_name = '_scaled_mm' if mode == 'fp8' else '_int_mm'
    op = getattr(torch, op_name)
    calls = []

    def record(*args, **kwargs):
        if mode == 'fp8':
            assert kwargs['bias'].dtype == kwargs['out_dtype'] == x.dtype
            flat = x.flatten(0, 1).float()
            row_scale = (flat.abs().amax(dim=1, keepdim=True) / 448).clamp_min(1e-12)
            torch.testing.assert_close(args[2], row_scale, rtol=0, atol=0)
            torch.testing.assert_close(args[3], layer.scale[None, :], rtol=0, atol=0)
            expected = (flat / row_scale).clamp(-448, 448).to(torch.float8_e4m3fn)
            assert torch.equal(args[0].view(torch.uint8), expected.view(torch.uint8))
        result = op(*args, **kwargs)
        calls.append(result.shape)
        return result

    monkeypatch.setattr(torch, op_name, record)
    actual = layer(x)
    assert calls == [(64, width)]
    ref = linear(x).float()
    error = (actual.float() - ref).flatten(0, 1)
    ref = ref.flatten(0, 1)
    tolerance = .08 if mode == 'fp8' else .025
    assert error[0].norm() / ref[0].norm() < tolerance
    assert error[1:].norm() / ref[1:].norm() < tolerance
