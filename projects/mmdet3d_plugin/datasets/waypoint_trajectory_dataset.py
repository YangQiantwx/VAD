import copy
import json
import os
from typing import Dict, List, Optional

import numpy as np
import torch
from mmcv.parallel import DataContainer as DC
from mmcv.utils import build_from_cfg
from mmdet.datasets import DATASETS, PIPELINES


class SimpleCompose:
    def __init__(self, transforms):
        self.transforms = []
        for transform in transforms:
            if isinstance(transform, dict):
                transform = build_from_cfg(transform, PIPELINES)
            self.transforms.append(transform)

    def __call__(self, results):
        for transform in self.transforms:
            results = transform(results)
            if results is None:
                return None
        return results


@DATASETS.register_module()
class WaypointTrajectoryDataset:
    """Dataset wrapper for SA-Lens waypoint style export."""

    def __init__(
        self,
        data_root: str,
        pipeline: List[Dict],
        queue_length: int = 3,
        fut_ts: Optional[int] = None,
        test_mode: bool = False,
    ) -> None:
        self.data_root = data_root
        self.queue_length = queue_length
        self.fut_ts = fut_ts
        self.test_mode = test_mode
        self.pipeline = SimpleCompose(pipeline)

        self.data_list = self._load_data()
        self.token2index = {sample["sample_token"]: idx for idx, sample in enumerate(self.data_list)}

    def __len__(self) -> int:
        return len(self.data_list)

    def _load_json(self, path: str):
        if not os.path.exists(path):
            return []
        with open(path, "r") as f:
            data = json.load(f)
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            if "sample_token" in data:
                return [data]
            return [dict(sample_token=k, **v) for k, v in data.items()]
        return []

    def _load_waypoints(self, scene_dir: str) -> Dict[str, np.ndarray]:
        waypoint_file = os.path.join(scene_dir, "waypoint_trajectory.json")
        mapping: Dict[str, np.ndarray] = {}
        for entry in self._load_json(waypoint_file):
            token = entry.get("sample_token")
            traj = entry.get("ego_xyz_nusc") or entry.get("ego_xyz")
            if token is None or traj is None:
                continue
            traj = np.asarray(traj, dtype=np.float32)
            if traj.ndim != 2 or traj.shape[1] < 2:
                continue
            mapping[token] = traj
        return mapping

    def _load_samples(self, scene_dir: str) -> List[Dict]:
        sample_records = self._load_json(os.path.join(scene_dir, "sample.json"))
        sample_data_records = self._load_json(os.path.join(scene_dir, "sample_data.json"))
        data_by_sample = {}
        for record in sample_data_records:
            if record.get("sensor_modality") != "camera":
                continue
            sample_token = record.get("sample_token")
            if sample_token is None:
                continue
            data_by_sample[sample_token] = record

        samples = []
        for record in sample_records:
            token = record.get("token")
            data = data_by_sample.get(token, {})
            filename = data.get("filename")
            if filename is None:
                continue
            samples.append(
                dict(
                    token=token,
                    filename=os.path.join(scene_dir, filename),
                    scene_token=record.get("scene_token"),
                    prev=record.get("prev"),
                    next=record.get("next"),
                    timestamp=record.get("timestamp", 0),
                    width=data.get("width"),
                    height=data.get("height"),
                )
            )
        samples.sort(key=lambda x: x.get("timestamp", 0))
        return samples

    def _scene_directories(self) -> List[str]:
        if os.path.isdir(os.path.join(self.data_root, "images")):
            return [self.data_root]
        scene_dirs = []
        for entry in sorted(os.listdir(self.data_root)):
            full_path = os.path.join(self.data_root, entry)
            if os.path.isdir(full_path):
                scene_dirs.append(full_path)
        return scene_dirs

    def _load_data(self) -> List[Dict]:
        dataset = []
        for scene_dir in self._scene_directories():
            scene_name = os.path.basename(scene_dir.rstrip(os.sep))
            waypoints = self._load_waypoints(scene_dir)
            samples = self._load_samples(scene_dir)
            for frame_idx, sample in enumerate(samples):
                token = sample["token"]
                traj = waypoints.get(token)
                if traj is None:
                    continue
                dataset.append(
                    dict(
                        scene_name=scene_name,
                        scene_token=sample.get("scene_token", scene_name),
                        sample_token=token,
                        frame_idx=frame_idx,
                        prev_token=sample.get("prev"),
                        next_token=sample.get("next"),
                        img_path=sample["filename"],
                        timestamp=sample.get("timestamp", 0),
                        width=sample.get("width"),
                        height=sample.get("height"),
                        future_traj=traj,
                    )
                )
        return dataset

    def _get_queue_indices(self, index: int) -> List[int]:
        indices = [index]
        token = self.data_list[index].get("prev_token")
        while len(indices) < self.queue_length:
            if token is None:
                indices.insert(0, indices[0])
                continue
            prev_index = self.token2index.get(token)
            if prev_index is None:
                indices.insert(0, indices[0])
                token = None
            else:
                indices.insert(0, prev_index)
                token = self.data_list[prev_index].get("prev_token")
        return indices

    def _prepare_single(self, sample: Dict) -> Dict:
        traj = sample["future_traj"].copy()
        if self.fut_ts is None:
            self.fut_ts = traj.shape[0]
        if traj.shape[0] >= self.fut_ts:
            traj = traj[: self.fut_ts]
        else:
            pad = np.zeros((self.fut_ts - traj.shape[0], traj.shape[1]), dtype=np.float32)
            traj = np.concatenate([traj, pad], axis=0)

        reference = traj[0]
        traj_xy = traj[:, :2] - reference[:2]
        fut_mask = np.ones((self.fut_ts,), dtype=np.float32)

        results = dict(
            img_path=sample["img_path"],
            sample_token=sample["sample_token"],
            scene_token=sample["scene_token"],
            prev_token=sample.get("prev_token"),
            next_token=sample.get("next_token"),
            frame_idx=sample.get("frame_idx", 0),
            timestamp=sample.get("timestamp", 0) / 1e6,
            can_bus=np.zeros((18,), dtype=np.float32),
            gt_bboxes_3d=None,
            gt_labels_3d=torch.zeros((0,), dtype=torch.long),
            map_gt_bboxes_3d=None,
            map_gt_labels_3d=torch.zeros((0,), dtype=torch.long),
            gt_attr_labels=torch.zeros((0,), dtype=torch.float32),
            ego_his_trajs=torch.zeros((self.queue_length, 2), dtype=torch.float32),
            ego_fut_trajs=torch.from_numpy(traj_xy).float().unsqueeze(0),
            ego_fut_masks=torch.from_numpy(fut_mask).float().unsqueeze(0).unsqueeze(0),
            ego_fut_cmd=torch.zeros((1, 1, 3), dtype=torch.float32),
            ego_lcf_feat=torch.zeros((1, 1, 9), dtype=torch.float32),
            fut_valid_flag=True,
        )
        return results

    def _combine_queue(self, queue: List[Dict]):
        imgs = [item["img"].data for item in queue]
        metas = {}
        for idx, item in enumerate(queue):
            meta = copy.deepcopy(item["img_metas"].data)
            meta["prev_bev"] = idx != len(queue) - 1
            metas[idx] = meta
        merged = queue[-1]
        merged["img"] = DC(torch.stack(imgs, dim=0), stack=True)
        merged["img_metas"] = DC(metas, cpu_only=True)
        return merged

    def prepare_train_data(self, index: int):
        indices = self._get_queue_indices(index)
        data_queue = []
        for idx in indices:
            sample = self.data_list[idx]
            results = self._prepare_single(sample)
            processed = self.pipeline(results)
            if processed is None:
                return None
            data_queue.append(processed)
        return self._combine_queue(data_queue)

    def prepare_test_data(self, index: int):
        return self.prepare_train_data(index)

    def __getitem__(self, index: int):
        if self.test_mode:
            return self.prepare_test_data(index)
        return self.prepare_train_data(index)

    def evaluate(self, results, logger=None):
        return {}
