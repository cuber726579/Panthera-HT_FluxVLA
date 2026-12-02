"""Decode the exported video and action windows with the repository's training readers."""
import json
import os
import subprocess
import sys

import av
import numpy as np
import pyarrow.parquet as pq
import pytest

from deploy.tools.export_dagger_dataset import CAMERAS, IMAGE_KEYS, JOINTS, export, write_lines


def synth(path, pure):
    path.mkdir()
    rows = []
    for i in range(20):
        source = 'policy' if pure or i < 2 else 'human'
        if i == 10:
            source = 'braking'
        if i == 16:
            continue
        label = [i/100]*6 + [1.71]
        rows.append(dict(event='command', step=i, host_monotonic_ns=i*33_333_333, action_source=source,
                         is_intervention=source == 'human', segment_id=int(i>=8), follower_measured_sdk=[.4]*7,
                         action_sdk=label if source != 'braking' else None, applied_sdk=[.5]*7))
    write_lines(path/'rollout.jsonl', rows)
    (path/'episode_meta.json').write_text(json.dumps(dict(episode_id=path.name, success=True, instruction='pick')))
    for key in CAMERAS:
        directory = path/key
        directory.mkdir()
        frames = []
        with av.open(str(directory/'video.mp4'), 'w') as out:
            stream = out.add_stream('libx264', rate=30)
            stream.width, stream.height = 32, 24
            for i in range(20):
                if i in (4, 5):
                    continue
                rgb = np.full((24, 32, 3), 9*i, np.uint8)
                for packet in stream.encode(av.VideoFrame.from_ndarray(rgb, format='rgb24')):
                    out.mux(packet)
                frames.append(dict(host_monotonic_ns=i*33_333_333-10, video_frame_index=len(frames)))
            for packet in stream.encode():
                out.mux(packet)
        write_lines(directory/'frames.jsonl', frames)


def test_segments_alignment_batches_and_arm(tmp_path):
    mixed, pure = tmp_path/'mixed', tmp_path/'pure'
    synth(mixed, False)
    synth(pure, True)
    sft, arm = tmp_path/'sft', tmp_path/'arm'
    report = export([mixed, pure], sft, min_segment_steps=2)
    assert report == dict(stale_camera_steps=1, episodes=5, frames=3+2+2+5+3)
    records = [json.loads(l) for l in (sft/'meta/episodes.jsonl').read_text().splitlines()]
    assert [(r['start_step'], r['end_step']) for r in records] == [(2, 4), (6, 7), (8, 9), (11, 15), (17, 19)]
    info = json.loads((sft/'meta/info.json').read_text())
    assert info['features']['action']['names'] == JOINTS and info['fps'] == 30
    video = sft / info['video_path'].format(episode_index=0, episode_chunk=0, video_key=IMAGE_KEYS[0])
    with av.open(str(video)) as c:
        pixels = [f.to_ndarray(format='rgb24').mean() for f in c.decode(video=0)]
    np.testing.assert_allclose(pixels, [18, 27, 27], atol=3)
    export([mixed], arm, mode='arm-awbc')
    table = pq.read_table(next((arm/'data').rglob('*.parquet'))).to_pydict()
    assert table['frame_index'] == [i for i in range(20) if i not in (5, 10, 16)]
    np.testing.assert_allclose(table['action'][0][-1], 1.71)
    assert export([pure], tmp_path/'autonomous', include_autonomous=True, min_segment_steps=2)['frames'] == 17
    # Fresh process isolates ARM's lightweight registry from other FluxVLA test modules.
    subprocess.run([sys.executable, '-c', '''
import sys
import numpy as np
from scripts.infer_arm_progress import _install_lightweight_fluxvla_imports
_install_lightweight_fluxvla_imports()
from fluxvla.datasets.arm_dataset import ARMDataset
from fluxvla.datasets.parquet_dataset import ParquetDataset
from fluxvla.transforms.transform_inputs import ProcessParquetInputs
from torch.utils.data import DataLoader, Dataset
from deploy.tools.export_dagger_dataset import IMAGE_KEYS
reader = ParquetDataset(sys.argv[1], [], action_key='action', window_start_idx=0, action_window_size=2)
reader.transforms.append(ProcessParquetInputs(['actions', 'observation.state'], list(IMAGE_KEYS)))
class TrainingSamples(Dataset):
    def __len__(self): return len(reader)
    def __getitem__(self, i): return reader.__getitem__(i, {'private': {}})
batch = next(iter(DataLoader(TrainingSamples(), batch_size=2)))
assert batch['actions'].shape == (2, 2, 7)
np.testing.assert_allclose(batch['actions'][:, 0, 6], 1.71)
np.testing.assert_allclose(batch['observation.state'], .4)
assert len(batch['images']) == 2 and batch['images'][0].shape == (2, 3, 24, 32)
arm = ARMDataset(sys.argv[2], list(IMAGE_KEYS), [], training=False)
assert arm[0]['states'].shape == (5, 7)
assert arm.episode_ranges[(0, 0)] == (0, 17)
from scripts.compute_arm_awbc_progress import _build_output_rows
from unittest.mock import patch
with patch('scripts.compute_arm_awbc_progress.run_strided_episode_inference', return_value=[
        dict(frame_index=0, interval_predictions=[0], cls_prob=.1),
        dict(frame_index=16, interval_predictions=[1], cls_prob=.9)]):
    rows = _build_output_rows(arm, None, None, 16, 'cpu')
    assert [r['frame_index'] for r in rows] == list(arm.dataset['frame_index'])
    assert rows[-1]['frame_index'] == 19 and rows[-1]['index'] == 16
''', str(sft), str(arm)], check=True, env={**os.environ, 'HF_DATASETS_CACHE': str(tmp_path/'cache'),
                                          'HF_DATASETS_OFFLINE': '1'})


def test_host_clock_gap_splits_even_with_consecutive_steps(tmp_path):
    source = tmp_path/'run'
    synth(source, True)
    commands = [json.loads(line) for line in (source/'rollout.jsonl').read_text().splitlines()]
    for row in commands:
        if row['step'] >= 13:
            row['host_monotonic_ns'] += 200_000_000
    write_lines(source/'rollout.jsonl', commands)
    out = tmp_path/'out'
    export([source], out, include_autonomous=True, max_frame_age_s=.5, min_segment_steps=2)
    episodes = [json.loads(line) for line in (out/'meta/episodes.jsonl').read_text().splitlines()]
    assert all(not (e['start_step'] < 13 <= e['end_step']) for e in episodes)


def test_no_partial_dataset_on_bad_input(tmp_path):
    with pytest.raises(FileNotFoundError):
        export([tmp_path/'absent'], tmp_path/'out')
    assert not (tmp_path/'out').exists()
