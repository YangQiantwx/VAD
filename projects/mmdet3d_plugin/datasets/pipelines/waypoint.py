import copy
from typing import Sequence

import mmcv
import numpy as np
import torch
from mmcv.parallel import DataContainer as DC

from mmdet.datasets import PIPELINES


@PIPELINES.register_module()
class LoadWaypointImageFromFile:
    """Load a single RGB image from file for the waypoint dataset."""

    def __init__(self, to_float32: bool = False, color_type: str = "color") -> None:
        self.to_float32 = to_float32
        self.color_type = color_type

    def __call__(self, results):
        filename = results["img_path"]
        img = mmcv.imread(filename, flag=self.color_type)
        if img is None:
            raise FileNotFoundError(f"Image file not found: {filename}")
        if self.to_float32:
            img = img.astype(np.float32)
        results["filename"] = filename
        results["ori_shape"] = img.shape
        results["img_shape"] = img.shape
        results["img"] = img
        return results


@PIPELINES.register_module()
class NormalizeWaypointImage:
    """Normalize image with mean/std for waypoint dataset."""

    def __init__(self, mean: Sequence[float], std: Sequence[float], to_rgb: bool = True) -> None:
        self.mean = np.array(mean, dtype=np.float32)
        self.std = np.array(std, dtype=np.float32)
        self.to_rgb = to_rgb

    def __call__(self, results):
        img = results["img"].astype(np.float32)
        if self.to_rgb:
            img = mmcv.bgr2rgb(img)
        img = (img - self.mean) / self.std
        results["img"] = img
        results["img_norm_cfg"] = dict(mean=self.mean, std=self.std, to_rgb=self.to_rgb)
        return results


@PIPELINES.register_module()
class PadWaypointImage:
    """Pad image to make width and height divisible by size_divisor."""

    def __init__(self, size_divisor: int = 32) -> None:
        self.size_divisor = size_divisor

    def __call__(self, results):
        img = results["img"]
        padded = mmcv.impad_to_multiple(img, self.size_divisor)
        results["img"] = padded
        results["pad_shape"] = padded.shape
        return results


@PIPELINES.register_module()
class FormatWaypointBundle:
    """Pack waypoint dataset inputs into DataContainers."""

    def __init__(self, with_ego: bool = True) -> None:
        self.with_ego = with_ego

    def __call__(self, results):
        img = results.pop("img")
        if "pad_shape" not in results:
            results["pad_shape"] = img.shape
        tensor_img = torch.from_numpy(img).permute(2, 0, 1).contiguous()
        results["img"] = DC(tensor_img, stack=True)

        meta = dict(
            filename=results.get("filename", results.get("img_path")),
            ori_shape=results.get("ori_shape", tensor_img.shape[-2:]),
            img_shape=results.get("img_shape", tensor_img.shape[-2:]),
            pad_shape=results.get("pad_shape"),
            scale_factor=1.0,
            flip=False,
            pcd_horizontal_flip=False,
            pcd_vertical_flip=False,
            box_mode_3d="LIDAR",
            box_type_3d="LiDAR",
            img_norm_cfg=results.get("img_norm_cfg", dict(mean=np.zeros(3), std=np.ones(3), to_rgb=True)),
            sample_idx=results.get("sample_token"),
            prev_idx=results.get("prev_token"),
            next_idx=results.get("next_token"),
            scene_token=results.get("scene_token"),
            frame_idx=results.get("frame_idx"),
            can_bus=results.get("can_bus", np.zeros(18, dtype=np.float32)),
            timestamp=results.get("timestamp", 0.0),
        )
        results["img_metas"] = DC(meta, cpu_only=True)

        # Detection annotations are optional for the waypoint dataset.
        results["gt_bboxes_3d"] = DC(results.get("gt_bboxes_3d"), cpu_only=True)
        results["gt_labels_3d"] = DC(results.get("gt_labels_3d"), stack=False)
        results["map_gt_bboxes_3d"] = DC(results.get("map_gt_bboxes_3d"), cpu_only=True)
        results["map_gt_labels_3d"] = DC(results.get("map_gt_labels_3d"), stack=False)
        results["gt_attr_labels"] = DC(results.get("gt_attr_labels"), stack=False)

        if self.with_ego:
            results["ego_his_trajs"] = DC(results.get("ego_his_trajs"), stack=True)
            results["ego_fut_trajs"] = DC(results.get("ego_fut_trajs"), stack=True)
            results["ego_fut_masks"] = DC(results.get("ego_fut_masks"), stack=True)
            results["ego_fut_cmd"] = DC(results.get("ego_fut_cmd"), stack=True)
            results["ego_lcf_feat"] = DC(results.get("ego_lcf_feat"), stack=True)

        fut_valid_flag = torch.tensor(results.get("fut_valid_flag", True), dtype=torch.bool)
        results["fut_valid_flag"] = DC(fut_valid_flag, cpu_only=True)

        return results
