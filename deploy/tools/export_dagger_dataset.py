"""Export synchronized Panthera command and camera logs to a LeRobot v2.1 dataset."""
import argparse
from bisect import bisect_right
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from deploy.core.types import CAMERA_KEYS as CAMERAS, JOINT_NAMES
from deploy.tools.metadata import EpisodeMetadata

IMAGE_KEYS = tuple('observation.images.' + name for name in CAMERAS)
JOINTS = list(JOINT_NAMES)
DATA = 'data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet'
VIDEO = 'videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4'


def json_lines(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_lines(path, rows):
    with path.open('w') as stream:
        for row in rows:
            print(json.dumps(row), file=stream)


class CameraFrames:
    def __init__(self, path, stack):
        import av
        rows = json_lines(path / 'frames.jsonl')
        self.times = [r['host_monotonic_ns'] for r in rows]
        self.indices = [r['video_frame_index'] for r in rows]
        if self.times != sorted(self.times) or self.indices != sorted(self.indices):
            raise ValueError(f'Unordered camera frames in {path}')
        self.container = stack.enter_context(av.open(str(path / 'video.mp4')))
        self.frames = self.container.decode(video=0)
        self.index = -1
        self.rgb = None

    def match(self, now, max_age):
        i = bisect_right(self.times, now) - 1
        if i >= 0 and now - self.times[i] <= max_age:
            return self.indices[i]

    def read(self, index):
        if index < self.index:
            raise ValueError('Camera frame order reversed')
        while self.index < index:
            frame = next(self.frames, None)
            if frame is None:
                raise ValueError('Camera metadata refers beyond end of video')
            self.rgb = frame.to_ndarray(format='rgb24')
            self.index += 1
        return self.rgb


def select_groups(commands, meta, cameras, mode, age, minimum, autonomous, report, fps=30):
    pure = (meta['success'] is True and not any(r['action_source'] == 'human' for r in commands)
            and not meta.get('human_steps', 0))
    groups, group = [], []
    previous = None
    for cmd in commands:
        src, step = cmd['action_source'], cmd['step']
        if previous and (step <= previous['step'] or cmd['host_monotonic_ns'] < previous['host_monotonic_ns']):
            raise ValueError('Command steps and timestamps must be ordered')
        split = previous and (step != previous['step'] + 1 or cmd['segment_id'] != previous['segment_id']
                              or round((cmd['host_monotonic_ns'] - previous['host_monotonic_ns']) * fps/1e9) > 1)
        previous = cmd
        usable = src == 'human' or src == 'policy' and (mode == 'arm-awbc' or autonomous and pure)
        indices = []
        if usable:
            indices = [camera.match(cmd['host_monotonic_ns'], age) for camera in cameras]
            if None in indices:
                report['stale_camera_steps'] += 1
                usable = False
        if mode == 'hg-dagger-sft' and (split or not usable) and group:
            groups.append(group)
            group = []
        if usable:
            group.append((cmd, indices))
    if group:
        groups.append(group)
    return [g for g in groups if mode == 'arm-awbc' or len(g) >= minimum]


def write_video(path, camera, indices, fps=30):
    import av
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), 'w') as container:
        stream = container.add_stream('libx264', rate=fps)
        frame = camera.read(indices[0])
        stream.height, stream.width = frame.shape[:2]
        stream.pix_fmt = 'yuv420p'
        stream.thread_count = 2
        for index in indices:
            frame = av.VideoFrame.from_ndarray(camera.read(index), format='rgb24')
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
        return [stream.height, stream.width, 3]


def write_table(path, group, episode, offset, task, success, mode, dim=7, fps=30):
    import pyarrow as pa
    import pyarrow.parquet as pq
    columns = {}
    stats = {}
    for key, field in [('observation.state', 'follower_measured_sdk'), ('action', 'action_sdk'),
                       ('applied_action', 'applied_sdk')]:
        values = np.asarray([c[field] for c, _ in group], dtype=np.float32)
        if values.shape != (len(group), dim) or not np.isfinite(values).all():
            raise ValueError(f'Invalid SDK vector for {key}')
        columns[key] = pa.array(values.tolist(), type=pa.list_(pa.float32(), dim))
        stats[key] = {f: getattr(values, f)(axis=0).tolist() for f in ('min', 'max', 'mean', 'std')}
        stats[key]['count'] = [len(values)]
        stats[key]['q01'], stats[key]['q99'] = np.quantile(values, [.01, .99], axis=0).tolist()
    n = len(group)
    columns.update(timestamp=pa.array(np.arange(n, dtype=np.float32)/fps),
                   episode_index=[episode]*n, index=list(range(offset, offset+n)), task_index=[task]*n,
                   frame_index=[c['step'] for c, _ in group] if mode == 'arm-awbc' else list(range(n)),
                   success=pa.array([success]*n, type=pa.bool_()))
    for key in ('action_source', 'is_intervention', 'segment_id'):
        columns[key] = [c[key] for c, _ in group]
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(columns), path)
    return stats


def export(episodes, output, *, mode='hg-dagger-sft', min_segment_steps=15, max_frame_age_s=.05,
           include_autonomous=False, image_keys=None):
    if (mode not in ('hg-dagger-sft', 'arm-awbc') or min_segment_steps < 1
            or not np.isfinite(max_frame_age_s) or max_frame_age_s < 0):
        raise ValueError('Invalid export settings')
    episodes = list(map(Path, episodes))
    if not episodes:
        raise ValueError('No episodes')
    schema = EpisodeMetadata.load(episodes[0])
    if any(EpisodeMetadata.load(directory) != schema for directory in episodes[1:]):
        raise ValueError('Inconsistent episode metadata')
    keys, dim, fps = schema.camera_keys, len(schema.joint_names), schema.fps
    if image_keys is None:
        image_keys = tuple('observation.images.' + name for name in keys)
    if len(set(image_keys)) != len(keys) or len(image_keys) != len(keys) or any(
            Path(k).name != k or k in ('', '.', '..') for k in image_keys):
        raise ValueError('Expected one distinct image feature name per stream')
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    tasks, records, stats = {}, [], []
    features = {key: dict(dtype='float32', names=list(schema.joint_names), shape=[dim])
                for key in ('action', 'observation.state', 'applied_action')}
    for k in ('frame_index', 'episode_index', 'index', 'task_index', 'timestamp',
              'action_source', 'is_intervention', 'segment_id', 'success'):
        dtype = dict(timestamp='float32', action_source='string', is_intervention='bool', success='bool')
        features[k] = dict(dtype=dtype.get(k, 'int64'), shape=[1], names=None)
    if set(image_keys) & features.keys():
        raise ValueError('Image key collides with a data column')
    count = 0
    report = dict(stale_camera_steps=0)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        root = Path(temp) / 'dataset'
        for directory in episodes:
            meta = json.loads((directory / 'episode_meta.json').read_text())
            commands = [r for r in json_lines(directory / 'rollout.jsonl') if r['event'] == 'command']
            with ExitStack() as stack:
                cameras = [CameraFrames(directory / key, stack) for key in keys]
                groups = select_groups(commands, meta, cameras, mode, max_frame_age_s * 1e9,
                                       min_segment_steps, include_autonomous, report, fps)
                for group in groups:
                    episode = len(records)
                    fmt = dict(episode_chunk=episode//1000, episode_index=episode)
                    task = tasks.setdefault(meta['instruction'], len(tasks))
                    values = write_table(root / DATA.format(**fmt), group, episode, count, task, meta['success'], mode, dim, fps)
                    for i, (camera, key) in enumerate(zip(cameras, image_keys)):
                        path = root / VIDEO.format(video_key=key, **fmt)
                        shape = write_video(path, camera, [indices[i] for _, indices in group], fps)
                        if key in features and features[key]['shape'] != shape:
                            raise ValueError(f'Inconsistent resolution for {key}')
                        features[key] = dict(dtype='video', shape=shape, names=['height', 'width', 'channels'],
                                             info={'video.fps': fps, 'video.codec': 'h264', 'video.pix_fmt': 'yuv420p',
                                                   'video.is_depth_map': False, 'has_audio': False})
                    count += len(group)
                    records.append(dict(episode_index=episode, tasks=[meta['instruction']], length=len(group),
                                        source_episode=meta['episode_id'], start_step=group[0][0]['step'],
                                        end_step=group[-1][0]['step']))
                    stats.append(dict(episode_index=episode, stats=values))
        if not records:
            raise ValueError(f'No eligible segments: {report}')
        metadata = root / 'meta'
        metadata.mkdir()
        info = dict(codebase_version='v2.1', robot_type=schema.robot_type, fps=fps, chunks_size=1000,
                    total_tasks=len(tasks), total_episodes=len(records), total_frames=count,
                    total_chunks=(len(records)+999)//1000, total_videos=len(records)*len(keys),
                    splits=dict(train=f'0:{len(records)}'), features=features, data_path=DATA, video_path=VIDEO)
        (metadata / 'info.json').write_text(json.dumps(info, indent=2))
        write_lines(metadata / 'tasks.jsonl', [dict(task_index=i, task=t) for t, i in tasks.items()])
        write_lines(metadata / 'episodes.jsonl', records)
        write_lines(metadata / 'episodes_stats.jsonl', stats)
        report.update(episodes=len(records), frames=count)
        (metadata / 'export_report.json').write_text(json.dumps(report, indent=2))
        root.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episodes', nargs='+', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=['hg-dagger-sft', 'arm-awbc'], default='hg-dagger-sft')
    parser.add_argument('--image-keys', nargs='+')
    parser.add_argument('--include-autonomous', action='store_true')
    parser.add_argument('--min-segment-steps', type=int, default=15)
    parser.add_argument('--max-frame-age-s', type=float, default=.05)
    print(json.dumps(export(**vars(parser.parse_args()))))


if __name__ == '__main__':
    main()
