# Training with SA-Lens Waypoint Data

This repository now provides a lightweight pipeline to fine-tune VAD on the
nuScenes-like export described in the task statement. The data layout is
expected to follow the structure produced by SA-Lens, where each scene folder
contains synchronized RGB frames together with metadata JSON files.

## Folder structure

```
data/waypoint/
└── <scene_id>/
    ├── images/
    │   ├── frame_000000_...png
    │   └── ...
    ├── depth/
    ├── masks/
    ├── waypoint_trajectory.json
    ├── sample.json
    ├── sample_data.json
    └── ... (other metadata files)
```

Only the RGB frames and the waypoint trajectories are required by the new
dataset loader. The remaining metadata files can stay untouched.

## Preparing the environment

Install the dependencies following the original instructions in
[`docs/install.md`](install.md). Afterwards make sure your dataset is placed at
`data/waypoint` (or update the `data_root` field in the config accordingly).

## Training

Use the dedicated config at
`projects/configs/VAD/VAD_tiny_waypoint.py`. It reuses the standard VAD
architecture while adapting the data pipeline to consume three consecutive
images and waypoint trajectories only.

```
python tools/train.py projects/configs/VAD/VAD_tiny_waypoint.py
```

By default the dataset wrapper searches all scene folders under
`data/waypoint`. If your dataset lives elsewhere, change the `data_root`
parameter inside the config.

## Notes

* Detection and HD-map supervision is optional for this dataset. When the
  metadata is missing, the new loss handling in `VAD_head.py` automatically
  skips those terms and only optimizes the planning objective.
* Each training sample uses a queue of three consecutive frames. If fewer
  frames are available at the beginning of a scene, the earliest frame is
  repeated to keep the queue length fixed.
* The dataset expects waypoint trajectories stored under the
  `ego_xyz_nusc` (or `ego_xyz`) key within `waypoint_trajectory.json`. Trajectories
  are converted to local XY displacements before being fed into the model.
