_base_ = ['./VAD_tiny_stage_2.py']

dataset_type = 'WaypointTrajectoryDataset'
data_root = 'data/waypoint/'

img_norm_cfg = dict(mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)

train_pipeline = [
    dict(type='LoadWaypointImageFromFile', to_float32=True),
    dict(type='NormalizeWaypointImage', **img_norm_cfg),
    dict(type='PadWaypointImage', size_divisor=32),
    dict(type='FormatWaypointBundle', with_ego=True),
]

test_pipeline = [
    dict(type='LoadWaypointImageFromFile', to_float32=True),
    dict(type='NormalizeWaypointImage', **img_norm_cfg),
    dict(type='PadWaypointImage', size_divisor=32),
    dict(type='FormatWaypointBundle', with_ego=True),
]

data = dict(
    samples_per_gpu=1,
    workers_per_gpu=2,
    train=dict(
        type=dataset_type,
        data_root=data_root,
        pipeline=train_pipeline,
        queue_length=3,
        fut_ts=20,
        test_mode=False,
    ),
    val=dict(
        type=dataset_type,
        data_root=data_root,
        pipeline=test_pipeline,
        queue_length=3,
        fut_ts=20,
        test_mode=True,
    ),
    test=dict(
        type=dataset_type,
        data_root=data_root,
        pipeline=test_pipeline,
        queue_length=3,
        fut_ts=20,
        test_mode=True,
    ),
)

evaluation = dict(interval=1, pipeline=test_pipeline, metric=[])

load_from = None
