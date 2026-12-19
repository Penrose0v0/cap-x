import pathlib
import time
from typing import Any

import numpy as np
import open3d as o3d
import viser.transforms as vtf
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation as SciRotation

from capx.envs.base import BaseEnv
from capx.envs.simulators.variant_action_noise import perturb_target_position
from capx.integrations.base_api import ApiBase
from capx.integrations.franka.common import solve_ik_with_convergence
from capx.integrations.vision.graspnet import init_contact_graspnet
from capx.integrations.vision.owlvit import init_owlvit
from capx.integrations.motion.pyroki_context import get_pyroki_context
from capx.integrations.vision.sam2 import init_sam2
from capx.integrations.vision.sam3 import init_sam3
from capx.utils.camera_utils import obs_get_rgb
from capx.utils.depth_utils import (
    deproject_pixel_to_camera,
    depth_color_to_pointcloud,
    depth_to_pointcloud,
    depth_to_rgb,
)


def _draw_boxes(
    rgb: np.ndarray, boxes: list[list[float]], labels: list[str], scores: list[float] | None = None
) -> Image.Image:
    img = Image.fromarray(rgb.copy())
    draw = ImageDraw.Draw(img)
    for b, lab in zip(boxes, labels, strict=False):
        x1, y1, x2, y2 = b
        draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=3)
        draw.text((x1, max(0, y1 - 12)), lab, fill=(255, 0, 0))
    if scores is not None:
        for b, score in zip(boxes, scores, strict=False):
            x1, y1, x2, y2 = b
            draw.text((x1 + 100, max(0, y1 - 12)), f"{score:.2f}", fill=(255, 0, 0))
    return img


class FrankaTwoArmLiftApi(ApiBase):
    """Robot control API for two-arm lift task using vision-based perception (Non-privileged).

    All positions/orientations are in robot0's base frame (x from arm 0 toward arm 1, z up).

    Functions:
      - get_pot_pose() -> (position: np.ndarray, quaternion_wxyz: np.ndarray)
      - get_handle0_pos() -> np.ndarray
      - get_handle1_pos() -> np.ndarray
      - get_arm0_gripper_pose() -> (position: np.ndarray, quaternion_wxyz: np.ndarray)
      - get_arm1_gripper_pose() -> (position: np.ndarray, quaternion_wxyz: np.ndarray)
      - goto_pose_arm0(position, quaternion_wxyz, z_approach=0.0) -> None
      - open_gripper_arm0() -> None
      - close_gripper_arm0() -> None
      - goto_pose_arm1(position, quaternion_wxyz, z_approach=0.0) -> None
      - open_gripper_arm1() -> None
      - close_gripper_arm1() -> None
      - goto_pose_both(position0, quaternion_wxyz0, position1, quaternion_wxyz1, z_approach=0.0) -> None
    """

    # Fingertip TCP relative to the panda_hand frame (the IK target link).
    _TCP_OFFSET = np.array([0.0, 0.0, -0.107], dtype=np.float64)

    def __init__(self, env: BaseEnv) -> None:
        super().__init__(env)
        # Lazy-import to keep startup light
        import viser.transforms as vtf_mod  # type: ignore

        from capx.integrations.motion import pyroki_snippets as pks  # type: ignore

        ctx = get_pyroki_context("panda_description", target_link_name="panda_hand")
        self._robot = ctx.robot
        self._target_link_name = ctx.target_link_name
        self._pks = pks
        self._vtf = vtf_mod
        self.cfg = None
        # For Arm 1 (robot1), use same robot model but different config
        self.cfg_1 = None
        self._handle_cache: dict[str, tuple[tuple[int, bytes], np.ndarray]] = {}

        self._debug = False

        # Vision initialization
        # NOTE: OWL-ViT is loaded locally per worker process (no server option available),
        # which can cause CUDA OOM with many workers. Consider reducing num_workers if OOM occurs.
        # SAM2 and Contact GraspNet use server-based inference and don't load models locally.
        print("init franka two arm lift api (vision)")
        self.owl_vit_det_fn = init_owlvit(device="cuda")
        print("init owlvit det fn")
        self.sam2_seg_fn = init_sam2(device="cuda")
        print("init sam2 seg fn")
        self.grasp_net_plan_fn = init_contact_graspnet(device="cuda")
        print("init grasp net plan fn")
        # SAM3 text-prompted segmentation is the primary perception path: on fresh scenes it
        # found the right handle every time, while OWL-ViT boxes + SAM2 sometimes latched onto
        # the wrong object. OWL-ViT + SAM2 remain the fallback when SAM3 returns nothing.
        self.sam3_seg_fn = init_sam3()
        print("init sam3 seg fn")

    def functions(self) -> dict[str, Any]:
        return {
            "get_pot_pose": self.get_pot_pose,
            "get_handle0_pos": self.get_handle0_pos,
            "get_handle1_pos": self.get_handle1_pos,
            "get_arm0_gripper_pose": self.get_arm0_gripper_pose,
            "get_arm1_gripper_pose": self.get_arm1_gripper_pose,
            # "update_handle0_pose_viser": self.update_handle0_pose_viser,
            # "update_handle1_pose_viser": self.update_handle1_pose_viser,
            # "update_handle0_bbox_center_viser": self.update_handle0_bbox_center_viser,
            # "update_handle1_bbox_center_viser": self.update_handle1_bbox_center_viser,
            "goto_pose_arm0": self.goto_pose_arm0,
            "open_gripper_arm0": self.open_gripper_arm0,
            "close_gripper_arm0": self.close_gripper_arm0,
            "goto_pose_arm1": self.goto_pose_arm1,
            "open_gripper_arm1": self.open_gripper_arm1,
            "close_gripper_arm1": self.close_gripper_arm1,
            "goto_pose_both": self.goto_pose_both,
        }

    # ----------------------- Helper Methods from FrankaControlApi -----------------------

    def _get_segmentation_map(
        self,
        obs: dict[str, Any],
        rgb: np.ndarray,
        box: list[float] = None,
        text_prompt: str = "object",
    ) -> np.ndarray:
        # Use agentview which is the main camera in RobosuiteTwoArmLiftEnv
        images = obs["agentview"]["images"]
        segmentation = images.get("segmentation")
        if segmentation is not None:
            if segmentation.ndim == 2:
                segmentation = segmentation[..., None]
            return segmentation.astype(np.int32, copy=False)

        print("Running SAM2 segmentation with box:", box)

        # SAM2 uses box parameter and max_masks
        max_masks = 10
        masks = self.sam2_seg_fn(rgb, box=box, max_masks=max_masks)

        if len(masks) == 0:
            raise RuntimeError("SAM2 returned no masks while attempting to segment scene.")

        if box is not None:
            # Just use mask with the highest score
            max_score = -1
            max_idx = -1
            for idx, entry in enumerate(masks):
                score = entry.get("score")
                if score is not None and score > max_score:
                    max_score = score
                    max_idx = idx
            if max_idx >= 0:
                masks = [masks[max_idx]]

        height, width = rgb.shape[:2]
        seg_map = np.zeros((height, width, 1), dtype=np.int32)
        for idx, entry in enumerate(masks, start=1):
            mask_obj = entry.get("mask") if isinstance(entry, dict) else None
            if mask_obj is None and hasattr(entry, "mask"):
                mask_obj = entry.mask
            if mask_obj is None:
                continue
            mask = np.asarray(mask_obj, dtype=bool)
            if mask.shape != (height, width):
                try:
                    mask = mask.reshape(height, width)
                except ValueError:
                    continue
            if mask.any():
                seg_map[mask, 0] = idx

        if seg_map.max() == 0:
            print("No masks found with box, Running SAM2 segmentation with global method")
            # Try again with global method (without box)
            masks = self.sam2_seg_fn(rgb, box=None, max_masks=max_masks)

            if len(masks) == 0:
                raise RuntimeError("SAM2 returned no masks while attempting to segment scene.")

            height, width = rgb.shape[:2]
            seg_map = np.zeros((height, width, 1), dtype=np.int32)
            for idx, entry in enumerate(masks, start=1):
                mask_obj = entry.get("mask") if isinstance(entry, dict) else None
                if mask_obj is None and hasattr(entry, "mask"):
                    mask_obj = entry.mask
                if mask_obj is None:
                    continue
                mask = np.asarray(mask_obj, dtype=bool)
                if mask.shape != (height, width):
                    try:
                        mask = mask.reshape(height, width)
                    except ValueError:
                        continue
                if mask.any():
                    seg_map[mask, 0] = idx

        if seg_map.max() == 0:
            raise RuntimeError("SAM2 masks were empty; cannot build segmentation map.")
        return seg_map

    def _compute_bbox_indices(
        self, box: list[float], shape: tuple[int, int]
    ) -> tuple[int, int, int, int]:
        height, width = shape
        x1 = int(np.clip(np.floor(box[0]), 0, width - 1))
        y1 = int(np.clip(np.floor(box[1]), 0, height - 1))
        x2 = int(np.clip(np.ceil(box[2]), x1 + 1, width))
        y2 = int(np.clip(np.ceil(box[3]), y1 + 1, height))
        return x1, x2, y1, y2

    def _select_instance_from_box(
        self, segmentation: np.ndarray, box: list[float]
    ) -> tuple[int, np.ndarray]:
        height, width = segmentation.shape[:2]
        x1, x2, y1, y2 = self._compute_bbox_indices(box, (height, width))
        seg_crop = segmentation[y1:y2, x1:x2]
        unique_vals, counts = np.unique(seg_crop, return_counts=True)
        valid_mask = unique_vals > 0
        if not np.any(valid_mask):
            # Fallback: If no overlap found but segmentation map has only one instance,
            # use that instance directly (common when box prompt was used and mask is slightly offset)
            if segmentation.max() == 1:
                return 1, seg_crop
            raise RuntimeError("No segmented instance overlaps detection bounding box.")
        unique_vals = unique_vals[valid_mask]
        counts = counts[valid_mask]
        queried_instance_idx = int(unique_vals[np.argmax(counts)])
        return queried_instance_idx, seg_crop

    def _get_handle_pose_with_graspnet(
        self,
        object_name: str,
        index: int = 0,
        disambiguate_pair_by_x_side: str | None = None,
    ) -> tuple[None, None, np.ndarray]:
        """Centroid of the segmented object's 3D points (kept for the legacy 3-tuple shape).

        Returns:
            (None, None, centroid): centroid is (3,) XYZ in robot0's base frame.
        """
        points = self._segment_object_points(object_name, index, disambiguate_pair_by_x_side)
        return None, None, np.mean(points, axis=0)

    @staticmethod
    def _mask_points_base(obs: dict[str, Any], mask: np.ndarray) -> np.ndarray:
        """(N, 3) robot0-base-frame points of the agentview depth pixels inside `mask`."""
        depth = np.asarray(obs["agentview"]["images"]["depth"])
        depth_2d = depth[:, :, 0] if depth.ndim == 3 else depth
        valid = np.asarray(mask, dtype=bool).reshape(-1) & np.isfinite(depth_2d).reshape(-1)
        points = depth_to_pointcloud(depth_2d, obs["agentview"]["intrinsics"])[valid]
        cam = vtf.SE3.from_rotation_and_translation(
            rotation=vtf.SO3(wxyz=obs["agentview"]["pose"][3:]),
            translation=obs["agentview"]["pose"][:3],
        )
        rot = np.asarray(cam.rotation().as_matrix(), dtype=np.float64)
        return points @ rot.T + np.asarray(cam.translation(), dtype=np.float64)

    def _segment_object_points_sam3(
        self,
        obs: dict[str, Any],
        object_name: str,
        index: int,
        disambiguate_pair_by_x_side: str | None,
    ) -> np.ndarray | None:
        """SAM3 text-prompted segmentation; None when SAM3 finds nothing usable."""
        rgb = obs_get_rgb(obs)["agentview"].copy()
        results = self.sam3_seg_fn(rgb, text_prompt=object_name)
        candidates = []
        for r in sorted(results, key=lambda r: r["score"], reverse=True)[:5]:
            pts = self._mask_points_base(obs, r["mask"])
            if len(pts) >= 20:
                candidates.append(pts)
        if not candidates:
            return None
        if disambiguate_pair_by_x_side is not None:
            # Two identical-looking objects: take the two best masks that are not the same
            # object, and return the one on the requested side.
            first = candidates[0]
            second = next(
                (c for c in candidates[1:] if np.linalg.norm(c.mean(0)[:2] - first.mean(0)[:2]) > 0.05),
                None,
            )
            if second is None:
                return None
            pair = [first, second]
            xs = [c.mean(0)[0] for c in pair]
            pick = int(np.argmax(xs)) if disambiguate_pair_by_x_side == "positive" else int(np.argmin(xs))
            return pair[pick]
        return candidates[index] if index < len(candidates) else None

    def _segment_object_points(
        self,
        object_name: str,
        index: int = 0,
        disambiguate_pair_by_x_side: str | None = None,
    ) -> np.ndarray:
        """Segment `object_name` (SAM3 text prompt; fallback OWL-ViT box + SAM2) and return its
        depth points.

        Args:
            object_name: (str) Text query.
            index: (int) Rank of the detection to use. Ignored when
                disambiguate_pair_by_x_side is set.
            disambiguate_pair_by_x_side: If "positive"/"negative", pick between the
                top-2 detections the one with the larger/smaller robot0-base-frame x (x points
                from arm 0 toward arm 1). Used when two visually-identical objects (e.g. both
                handles of the swapped grey pot) match the same query.

        Returns:
            points: (N, 3) XYZ of the segmented pixels in robot0's base frame (the camera pose
                in the observation is already expressed in that frame).
        """
        # Always get a fresh observation to avoid stale data from previous calls
        obs = self._env.get_observation()

        points = self._segment_object_points_sam3(obs, object_name, index, disambiguate_pair_by_x_side)
        if points is not None:
            return points
        print(f"SAM3 found no usable mask for {object_name!r}; falling back to OWL-ViT + SAM2.")

        rbg_imgs = obs_get_rgb(obs)
        rgb_image = rbg_imgs["agentview"]
        rgb = rgb_image.copy()  # Make a copy to avoid any potential in-place modifications

        # OwlViT Detection - always use fresh RGB
        dets = self.owl_vit_det_fn(rgb, texts=[[object_name]])

        if self._debug:
            raw_image = Image.fromarray(rgb_image.copy())
            raw_image.save(f"vision_det_original_{object_name}_{index}.jpg")

        if len(dets) == 0:
            raise ValueError(
                f"No detections for {object_name}; environment constraints or model mismatch"
            )

        # Sort detections by score descending
        dets.sort(key=lambda x: x["score"], reverse=True)

        candidate_limit = 5
        candidates = dets[:candidate_limit]

        if disambiguate_pair_by_x_side is not None:
            if disambiguate_pair_by_x_side not in ("positive", "negative"):
                raise ValueError(
                    f"disambiguate_pair_by_x_side must be 'positive' or 'negative', got {disambiguate_pair_by_x_side!r}"
                )
            if len(candidates) < 2:
                raise ValueError(
                    f"disambiguate_pair_by_x_side requires >=2 candidates for {object_name}, got {len(candidates)}"
                )
            # Take top-2 by score, then pick the one on the requested side.
            pair = candidates[:2]
            pair_x = [self._detection_base_x(obs, rgb, det, object_name) for det in pair]
            if disambiguate_pair_by_x_side == "positive":
                target_det = pair[int(np.argmax(pair_x))]
            else:
                target_det = pair[int(np.argmin(pair_x))]
        else:
            if index >= len(candidates):
                raise ValueError(
                    f"Requested index {index} for {object_name}, but only found {len(candidates)} candidates."
                )
            target_det = candidates[index]
        box = target_det["box"]

        if self._debug:
            img_out = _draw_boxes(rgb, [box], [target_det["label"]], scores=[target_det["score"]])
            img_out.save(f"vision_det_{object_name}_{index}.jpg")

        # Always get fresh depth data - ensure it's a numpy array copy
        depth_raw = obs["agentview"]["images"]["depth"]
        if isinstance(depth_raw, np.ndarray):
            depth = depth_raw.copy()
        else:
            depth = np.array(depth_raw)

        # Segmentation - always compute fresh segmentation
        # Pass object_name as text_prompt for SAM3
        segmentation = self._get_segmentation_map(obs, rgb, box=box, text_prompt=object_name)
        queried_instance_idx, seg_crop = self._select_instance_from_box(segmentation, box)

        # Calculate bbox center using actual 3D points from segmentation
        # This is more accurate than using a single pixel depth
        if depth.ndim == 3:
            depth_2d = depth[:, :, 0]
        else:
            depth_2d = depth

        # Get all points belonging to the segmented instance
        binary_map_nan_is_zero = (~np.isnan(depth_2d)).astype(int)
        seg_flat = (
            segmentation[:, :, 0].flatten() if segmentation.ndim == 3 else segmentation.flatten()
        )
        depth_flat = depth_2d.flatten()
        valid_mask = (binary_map_nan_is_zero.flatten().astype(bool)) & (
            seg_flat == queried_instance_idx
        )
        valid_indices = np.where(valid_mask)[0]

        if len(valid_indices) == 0:
            raise ValueError(
                f"No valid depth points found for segmented instance {queried_instance_idx} of {object_name}"
            )

        # Convert all valid pixels to 3D points
        all_points_3d = depth_to_pointcloud(depth_2d, obs["agentview"]["intrinsics"])
        points_3d = all_points_3d[valid_indices]

        if len(points_3d) == 0:
            raise ValueError(f"No valid 3D points found for {object_name} at index {index}")

        # Camera pose in the observation is in robot0's base frame.
        cam_extr_tf = vtf.SE3.from_rotation_and_translation(
            rotation=vtf.SO3(wxyz=obs["agentview"]["pose"][3:]),
            translation=obs["agentview"]["pose"][:3],
        )
        rot = np.asarray(cam_extr_tf.rotation().as_matrix(), dtype=np.float64)
        return points_3d @ rot.T + np.asarray(cam_extr_tf.translation(), dtype=np.float64)

    # ----------------------- Pose Getters -----------------------

    # Query strings passed straight to OWL-ViT / SAM3 for pot + handles. Declared per
    # swap_pot_config key so target_object_swap doesn't leave the integration querying
    # colors/shapes that no longer exist in the scene. Keep these in sync with
    # POT_CONFIG_SWAPS in capx/envs/simulators/robosuite_two_arm_lift_variants.py.
    _HANDLE_QUERIES_DEFAULT = {
        "pot": "red box-like pot",
        # Checked with SAM3 on fresh scenes (baseline, color_shift_mild, compound_hard; arms
        # both raised and still hovering over the pot): "green handle" / "blue handle" found the
        # right handle every time; "The green square frame" / "The blue square" and "green bar"
        # did not.
        "handle0": "green handle",
        "handle1": "blue handle",
    }
    # A strong color_tint (e.g. color_shift_strong turns the whole pot green) erases the
    # handle colors; use a color-free query for both handles and tell them apart by side
    # (6/6 fresh color_shift_strong scenes with SAM3, arms raised).
    _HANDLE_QUERIES_STRONG_TINT = {
        "pot": "box-like pot",
        "handle0": "pot handle",
        "handle1": "pot handle",
    }
    _HANDLE_QUERIES_BY_POT_SWAP = {
        # compact_solid_handle: uniform grey pot, both handles are visually identical
        # solid grey stubs, so both handles use the same query and are disambiguated by
        # side (see disambiguate_pair_by_x_side in _segment_object_points). SAM3 with this
        # query + side found both stubs on 6/6 fresh scenes ("pot handle": 0/6).
        "compact_solid_handle": {
            "pot": "grey pot",
            "handle0": "small grey cube",
            "handle1": "small grey cube",
        },
    }

    def _get_object_queries(self) -> dict[str, str]:
        """Return the (pot, handle0, handle1) query strings for the current variant.

        Reads swap_pot_config off the underlying variants env's variation_config so
        target_object_swap and any other pot-swapping variants don't leave the integration
        querying a description that no longer matches the scene. Falls back to the default
        queries when the underlying env doesn't expose a swap.
        """
        swap_key = None
        tint = None
        inner = getattr(self._env, "robosuite_env", None)
        if inner is not None:
            variation_config = getattr(inner, "variation_config", None)
            if variation_config is not None:
                swap_key = variation_config.get("swap_pot_config")
                tint = variation_config.get("color_tint")
        if swap_key and swap_key in self._HANDLE_QUERIES_BY_POT_SWAP:
            return self._HANDLE_QUERIES_BY_POT_SWAP[swap_key]
        if tint is not None and float(np.ptp(np.asarray(tint, dtype=np.float64)[:3])) > 0.3:
            return self._HANDLE_QUERIES_STRONG_TINT
        return self._HANDLE_QUERIES_DEFAULT

    def _detection_base_x(
        self, obs: dict, rgb: np.ndarray, det: dict, object_name: str
    ) -> float:
        """Return the robot0-base-frame x coordinate of a single OWL-ViT detection box's center.

        Cheap approximation used only to disambiguate top-2 candidates when both share
        the same query (see disambiguate_pair_by_x_side in _segment_object_points).
        Uses box-center pixel depth + camera intrinsics/extrinsics, without full
        segmentation, since we just need to compare which detection is on which side.
        """
        box = det["box"]
        x1, y1, x2, y2 = box
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)

        depth_raw = obs["agentview"]["images"]["depth"]
        depth = depth_raw.copy() if isinstance(depth_raw, np.ndarray) else np.array(depth_raw)
        depth_2d = depth[:, :, 0] if depth.ndim == 3 else depth

        h, w = depth_2d.shape[:2]
        cx = max(0, min(w - 1, cx))
        cy = max(0, min(h - 1, cy))
        depth_val = depth_2d[cy, cx]
        if np.isnan(depth_val) or depth_val <= 0:
            # Fall back to mean of surrounding valid pixels in a small window.
            r = 3
            y0, y1w = max(0, cy - r), min(h, cy + r + 1)
            x0, x1w = max(0, cx - r), min(w, cx + r + 1)
            patch = depth_2d[y0:y1w, x0:x1w]
            valid = patch[~np.isnan(patch) & (patch > 0)]
            if valid.size == 0:
                raise ValueError(
                    f"No valid depth in box center for {object_name} @ ({cx},{cy})"
                )
            depth_val = float(valid.mean())

        intrinsics = obs["agentview"]["intrinsics"]
        point_cam = deproject_pixel_to_camera((cx, cy), depth_val, intrinsics)
        cam_extr_tf = vtf.SE3.from_rotation_and_translation(
            rotation=vtf.SO3(wxyz=obs["agentview"]["pose"][3:]),
            translation=obs["agentview"]["pose"][:3],
        )
        point_cam_tf = vtf.SE3.from_translation(np.asarray(point_cam, dtype=np.float64))
        point_world_tf = cam_extr_tf @ point_cam_tf
        return float(point_world_tf.translation()[0])

    # Expected geometry used by the perception sanity checks (default PotWithHandles; the
    # target_object_swap pot is smaller, so the bounds are loose).
    _HANDLE_PAIR_DIST_RANGE_M = (0.15, 0.42)
    _HANDLE_PAIR_MAX_DZ_M = 0.05

    def _check_handle_pair(
        self, h0: np.ndarray, h1: np.ndarray, pot_xy: np.ndarray | None = None, verbose: bool = True
    ) -> bool:
        """Print a warning when two handle detections are not a plausible pair: they must be a
        pot-width apart, at about the same height, handle 0 on arm 0's side (smaller x) and, if
        the pot centre is known, on opposite sides of it. Returns True when the pair looks fine."""
        h0 = np.asarray(h0, dtype=np.float64)
        h1 = np.asarray(h1, dtype=np.float64)
        dist = float(np.linalg.norm(h0[:2] - h1[:2]))
        problems = []
        lo, hi = self._HANDLE_PAIR_DIST_RANGE_M
        if not lo <= dist <= hi:
            problems.append(f"handles are {dist:.3f} m apart in xy (expected {lo:.2f}-{hi:.2f} m)")
        if abs(h0[2] - h1[2]) > self._HANDLE_PAIR_MAX_DZ_M:
            problems.append(f"handle heights differ by {abs(h0[2] - h1[2]):.3f} m")
        if h0[0] >= h1[0]:
            problems.append(
                f"handle 0 (x={h0[0]:.3f}) is not on arm 0's side of handle 1 (x={h1[0]:.3f})"
            )
        if pot_xy is not None and dist > 1e-6:
            axis = (h1[:2] - h0[:2]) / dist
            rel = np.asarray(pot_xy, dtype=np.float64)[:2] - h0[:2]
            t = float(rel @ axis) / dist
            lateral = float(abs(rel[0] * axis[1] - rel[1] * axis[0]))
            # Loose bounds: the pot-body mask centroid itself is off by up to ~6 cm.
            if not (0.15 <= t <= 0.85) or lateral > 0.10:
                problems.append(
                    f"pot centre is not between the handles (fraction along handle0->handle1 "
                    f"= {t:.2f}, {lateral:.3f} m off the line)"
                )
        if problems and verbose:
            print(
                "WARNING: handle detections look inconsistent -- "
                + "; ".join(problems)
                + f". handle0={np.round(h0, 3).tolist()}, handle1={np.round(h1, 3).tolist()}."
                " A handle may be occluded (e.g. by a gripper) or mis-detected; move the arms"
                " out of the camera's view and perceive again."
            )
        return not problems

    def _remember_handle(self, name: str, pos: np.ndarray) -> None:
        """Cache a handle detection; when both handles were seen with no motion in between,
        sanity-check them as a pair."""
        # "No motion in between" = same step counter and bit-identical joints (the joints also
        # tell a new episode apart, since the step counter restarts at reset).
        try:
            state = np.concatenate([self._arm_joints(0), self._arm_joints(1)])
        except Exception:
            state = np.zeros(0)
        step = (int(getattr(self._env, "_sim_step_count", -1)), state.tobytes())
        self._handle_cache[name] = (step, np.asarray(pos, dtype=np.float64).copy())
        other = self._handle_cache.get("handle1" if name == "handle0" else "handle0")
        if other is not None and other[0] == step:
            h0 = pos if name == "handle0" else other[1]
            h1 = other[1] if name == "handle0" else pos
            self._check_handle_pair(h0, h1)

    def get_pot_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Get the pot's pose from vision (pot body + both handles are segmented).

        Args:
            None
        Returns:
            position: (3,) [x, y, z] in meters, robot0 base frame. x, y = centre of the pot
                body; z = height of the pot's top rim (the default pot is 0.14 m tall and its
                handle bars are 0.01 m below the rim).
            quaternion_wxyz: (4,) yaw-only rotation of the pot. The pot's local +y axis points
                from the pot centre toward handle 0 (and -y toward handle 1); the handle bars
                run along the pot's local x axis.
        """
        queries = self._get_object_queries()
        pot_pts = self._segment_object_points(queries["pot"])
        # The camera sees the pot's top and two outer walls, so the pot-mask centroid is biased
        # by a few cm; the handles sit symmetrically about the centre, so their midpoint is the
        # better xy estimate. The mask is used for the rim height and as a cross-check.
        mask_xy = np.median(pot_pts[:, :2], axis=0)
        rim_z = float(np.quantile(pot_pts[:, 2], 0.95))
        h0 = self.get_handle0_pos()
        h1 = self.get_handle1_pos()
        center_xy = 0.5 * (h0[:2] + h1[:2])
        # The pair itself was already checked (and warned about) when the second handle was
        # perceived; here add the cross-check against the pot body, and fall back to the
        # pot-body estimate when the handles are not a plausible pair.
        pair_ok = self._check_handle_pair(h0, h1, verbose=False)
        if pair_ok:
            self._check_handle_pair(h0, h1, pot_xy=mask_xy)
        else:
            print(
                f"WARNING get_pot_pose: using the pot-body estimate {np.round(mask_xy, 3).tolist()}"
                f" for the centre instead of the handle midpoint {np.round(center_xy, 3).tolist()}."
            )
            center_xy = mask_xy
        d = np.asarray(h0[:2] - h1[:2], dtype=np.float64)
        # local +y -> d  <=>  yaw = atan2(d_y, d_x) - pi/2
        yaw = float(np.arctan2(d[1], d[0]) - np.pi / 2.0)
        quat_wxyz = np.array([np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)], dtype=np.float64)
        position = np.array([center_xy[0], center_xy[1], rim_z], dtype=np.float64)
        return position, quat_wxyz

    def get_handle0_pos(self) -> np.ndarray:
        """Get the position of handle 0 (the handle on arm 0's side) using vision.

        Args:
            None
        Returns:
            position: (3,) [x, y, z] in meters, robot0 base frame: the centroid of the visible
                handle. On the standard pot each handle is a frame sticking 0.09 m out of the
                pot wall, and its graspable outer bar is ~0.03 m farther out from the pot than
                this centroid, at about the same height.
        """
        queries = self._get_object_queries()
        # When handle0 and handle1 share the same query (e.g. compact_solid_handle where the
        # two handles are visually identical), pick the top-2 detections and disambiguate by
        # side: handle0 = arm0's side.
        same_query = queries["handle0"] == queries["handle1"]
        _, _, bbox_center = self._get_handle_pose_with_graspnet(
            queries["handle0"],
            index=0,
            disambiguate_pair_by_x_side="negative" if same_query else None,
        )
        self._remember_handle("handle0", bbox_center)
        return bbox_center

    def get_handle1_pos(self) -> np.ndarray:
        """Get the position of handle 1 (the handle on arm 1's side) using vision.

        Args:
            None
        Returns:
            position: (3,) [x, y, z] in meters, robot0 base frame: the centroid of the visible
                handle (see get_handle0_pos).
        """
        queries = self._get_object_queries()
        same_query = queries["handle0"] == queries["handle1"]
        _, _, bbox_center = self._get_handle_pose_with_graspnet(
            queries["handle1"],
            index=0,
            disambiguate_pair_by_x_side="positive" if same_query else None,
        )
        self._remember_handle("handle1", bbox_center)
        return bbox_center

    def _tcp_pose_from_obs(self, key: str) -> tuple[np.ndarray, np.ndarray]:
        obs = self._env.get_observation()
        if key not in obs:
            raise ValueError(f"Environment does not provide {key}.")
        hand_pos = np.asarray(obs[key][:3], dtype=np.float64)
        quat_wxyz = np.asarray(obs[key][3:7], dtype=np.float64)
        rot = SciRotation.from_quat(quat_wxyz[[1, 2, 3, 0]])
        # The observation holds the hand (flange) frame; goto_pose_* positions the fingertip
        # TCP, 0.107 m further along the gripper's approach axis. Report the TCP so that
        # goto_pose_*(*get_*_gripper_pose()) is a no-op.
        return hand_pos - rot.apply(self._TCP_OFFSET), quat_wxyz

    def get_arm0_gripper_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Get the current gripper (fingertip TCP) pose of arm 0.

        This is the same point goto_pose_arm0 / goto_pose_both position, so passing the result
        straight back to goto_pose_arm0 leaves the arm where it is.

        Args:
            None
        Returns:
            position: (3,) XYZ in meters, robot0 base frame (point between the fingertips).
            quaternion_wxyz: (4,) WXYZ unit quaternion, robot0 base frame.
        """
        return self._tcp_pose_from_obs("robot0_cartesian_pos")

    def get_arm1_gripper_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Get the current gripper (fingertip TCP) pose of arm 1.

        This is the same point goto_pose_arm1 / goto_pose_both position, so passing the result
        straight back to goto_pose_arm1 leaves the arm where it is.

        Args:
            None
        Returns:
            position: (3,) XYZ in meters, robot0 base frame (point between the fingertips).
            quaternion_wxyz: (4,) WXYZ unit quaternion, robot0 base frame.
        """
        return self._tcp_pose_from_obs("robot1_cartesian_pos")

    def update_handle0_pose_viser(self, position: np.ndarray, quaternion_wxyz: np.ndarray) -> None:
        """Update the handle0 pose visualization in viser.

        Args:
            position: (3,) XYZ position in meters.
            quaternion_wxyz: (4,) WXYZ unit quaternion.
        Returns:
            None
        """
        if hasattr(self._env, "detected_poses"):
            self._env.detected_poses["handle0"] = (
                np.asarray(position, dtype=np.float64).reshape(3),
                np.asarray(quaternion_wxyz, dtype=np.float64).reshape(4),
            )

    def update_handle1_pose_viser(self, position: np.ndarray, quaternion_wxyz: np.ndarray) -> None:
        """Update the handle1 pose visualization in viser.

        Args:
            position: (3,) XYZ position in meters.
            quaternion_wxyz: (4,) WXYZ unit quaternion.
        Returns:
            None
        """
        if hasattr(self._env, "detected_poses"):
            self._env.detected_poses["handle1"] = (
                np.asarray(position, dtype=np.float64).reshape(3),
                np.asarray(quaternion_wxyz, dtype=np.float64).reshape(4),
            )

    def update_handle0_bbox_center_viser(self, position: np.ndarray) -> None:
        """Update the handle0 bounding box center visualization in viser.

        Args:
            position: (3,) XYZ position in meters.
        Returns:
            None
        """
        if not hasattr(self._env, "detected_bbox_centers"):
            self._env.detected_bbox_centers = {}
        bbox_pos = np.asarray(position, dtype=np.float64).reshape(3)
        self._env.detected_bbox_centers["handle0"] = bbox_pos

        # Ensure viser handles are created and updated immediately
        try:
            if hasattr(self._env, "viser_server") and self._env.viser_server is not None:
                if hasattr(self._env, "_viser_init_check"):
                    self._env._viser_init_check()
                if (
                    hasattr(self._env, "det_handle0_bbox_center_handle")
                    and self._env.det_handle0_bbox_center_handle is not None
                ):
                    self._env.det_handle0_bbox_center_handle.position = bbox_pos
                    self._env.det_handle0_bbox_center_handle.wxyz = np.array([1.0, 0.0, 0.0, 0.0])
                    print(f"Updated handle0 bbox center in viser: {bbox_pos}")
                else:
                    print("Warning: det_handle0_bbox_center_handle is None after _viser_init_check")
            else:
                print(
                    f"Warning: viser_server not available (hasattr: {hasattr(self._env, 'viser_server')})"
                )
        except Exception as e:
            print(f"Error updating handle0 bbox center in viser: {e}")
            import traceback

            traceback.print_exc()

    def update_handle1_bbox_center_viser(self, position: np.ndarray) -> None:
        """Update the handle1 bounding box center visualization in viser.

        Args:
            position: (3,) XYZ position in meters.
        Returns:
            None
        """
        if not hasattr(self._env, "detected_bbox_centers"):
            self._env.detected_bbox_centers = {}
        bbox_pos = np.asarray(position, dtype=np.float64).reshape(3)
        self._env.detected_bbox_centers["handle1"] = bbox_pos

        # Ensure viser handles are created and updated immediately
        try:
            if hasattr(self._env, "viser_server") and self._env.viser_server is not None:
                if hasattr(self._env, "_viser_init_check"):
                    self._env._viser_init_check()
                if (
                    hasattr(self._env, "det_handle1_bbox_center_handle")
                    and self._env.det_handle1_bbox_center_handle is not None
                ):
                    self._env.det_handle1_bbox_center_handle.position = bbox_pos
                    self._env.det_handle1_bbox_center_handle.wxyz = np.array([1.0, 0.0, 0.0, 0.0])
                    print(f"Updated handle1 bbox center in viser: {bbox_pos}")
                else:
                    print("Warning: det_handle1_bbox_center_handle is None after _viser_init_check")
            else:
                print(
                    f"Warning: viser_server not available (hasattr: {hasattr(self._env, 'viser_server')})"
                )
        except Exception as e:
            print(f"Error updating handle1 bbox center in viser: {e}")
            import traceback

            traceback.print_exc()

    # ----------------------- Motion Control Methods -----------------------

    # IK residual above which a target is reported as unreachable.
    _IK_POS_TOL_M = 0.01
    _IK_ORI_TOL_DEG = 5.0
    # IK position residual above which the arm is not moved at all.
    _IK_REFUSE_M = 0.05
    # Distance from target after the motion above which a warning is printed.
    _REACH_TOL_M = 0.02

    def _arm_joints(self, arm: int) -> np.ndarray:
        """Current 7 arm joint angles of robot `arm`, read from the simulator."""
        rs_env = getattr(self._env, "robosuite_env", None)
        if rs_env is not None:
            robot = rs_env.robots[arm]
            return np.array(rs_env.sim.data.qpos[robot._ref_joint_pos_indexes], dtype=np.float64)
        obs = self._env.get_observation()
        return np.asarray(obs[f"robot{arm}_joint_pos"], dtype=np.float64).reshape(7)

    def _hand_fk(self, cfg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(position, quaternion_wxyz) of the IK target link (panda_hand) in the arm's base frame."""
        link_idx = self._robot.links.names.index(self._target_link_name)
        pose = np.asarray(self._robot.forward_kinematics(np.asarray(cfg)), dtype=np.float64)[link_idx]
        return pose[4:7], pose[0:4]

    def _ik_residual(
        self, cfg: np.ndarray, hand_pos: np.ndarray, quat_wxyz: np.ndarray
    ) -> tuple[float, float]:
        pos, wxyz = self._hand_fk(cfg)
        pos_err = float(np.linalg.norm(pos - hand_pos))
        dot = float(abs(np.dot(wxyz / np.linalg.norm(wxyz), quat_wxyz / np.linalg.norm(quat_wxyz))))
        ori_err = float(np.degrees(2.0 * np.arccos(min(1.0, dot))))
        return pos_err, ori_err

    def _solve_arm_ik(
        self,
        hand_pos: np.ndarray,
        quat_wxyz: np.ndarray,
        seed_joints: np.ndarray,
        label: str,
    ) -> tuple[np.ndarray, float]:
        """Converging IK for the panda_hand target (in the arm's own base frame), warm-started
        from `seed_joints`. Falls back to an unseeded solve if the seeded one does not converge,
        and prints a warning with the residual when the target is still out of reach.

        Returns (joints (7,), position residual in meters)."""
        hand_pos = np.asarray(hand_pos, dtype=np.float64).reshape(3)
        quat_wxyz = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
        quat_wxyz = quat_wxyz / np.linalg.norm(quat_wxyz)
        seed = np.concatenate([np.asarray(seed_joints, dtype=np.float64).reshape(7), [0.04]])

        def vel_cost_fn(target_pose_wxyz_xyz: np.ndarray, prev_cfg: np.ndarray) -> np.ndarray:
            return self._pks.solve_ik_vel_cost(
                robot=self._robot,
                target_link_name=self._target_link_name,
                target_wxyz=target_pose_wxyz_xyz[:4],
                target_position=target_pose_wxyz_xyz[4:],
                prev_cfg=prev_cfg,
                initial_cfg=prev_cfg,
            )

        cfg = solve_ik_with_convergence(vel_cost_fn, quat_wxyz, hand_pos, seed, max_iters=15)
        pos_err, ori_err = self._ik_residual(cfg, hand_pos, quat_wxyz)
        if pos_err > self._IK_POS_TOL_M or ori_err > self._IK_ORI_TOL_DEG:
            alt = self._pks.solve_ik(
                robot=self._robot,
                target_link_name=self._target_link_name,
                target_position=hand_pos,
                target_wxyz=quat_wxyz,
            )
            alt_pos_err, alt_ori_err = self._ik_residual(alt, hand_pos, quat_wxyz)
            if alt_pos_err + 0.002 * alt_ori_err < pos_err + 0.002 * ori_err:
                cfg, pos_err, ori_err = alt, alt_pos_err, alt_ori_err
        if pos_err > self._IK_POS_TOL_M or ori_err > self._IK_ORI_TOL_DEG:
            action = (
                "The arm is NOT moved"
                if pos_err > self._IK_REFUSE_M
                else "The arm moves to that closest pose"
            )
            print(
                f"WARNING {label}: target pose is not reachable -- the closest IK solution is "
                f"{pos_err * 100:.1f} cm / {ori_err:.1f} deg away from the requested pose. "
                f"{action}; choose a nearer target or another orientation."
            )
        return np.asarray(cfg[:-1], dtype=np.float64).reshape(7), pos_err

    def _to_arm_base(self, arm: int, pos_b0: np.ndarray, quat_wxyz_b0: np.ndarray):
        """Express a robot0-base-frame pose in robot `arm`'s own base frame."""
        if arm == 0:
            return pos_b0, quat_wxyz_b0
        if not hasattr(self._env, "base_link_wxyz_xyz_0") or not hasattr(
            self._env, "base_link_wxyz_xyz_1"
        ):
            raise RuntimeError("Environment does not provide base transforms.")
        pose_b0 = self._vtf.SE3.from_rotation_and_translation(
            rotation=self._vtf.SO3(wxyz=quat_wxyz_b0), translation=pos_b0
        )
        base0 = self._vtf.SE3(wxyz_xyz=self._env.base_link_wxyz_xyz_0)
        base1 = self._vtf.SE3(wxyz_xyz=self._env.base_link_wxyz_xyz_1)
        pose_b1 = base1.inverse() @ base0 @ pose_b0
        return (
            np.asarray(pose_b1.translation(), dtype=np.float64).reshape(3),
            np.asarray(pose_b1.rotation().wxyz, dtype=np.float64).reshape(4),
        )

    def _plan_arm(
        self, arm: int, position: np.ndarray, quaternion_wxyz: np.ndarray, z_approach: float, label: str
    ) -> tuple[np.ndarray | None, np.ndarray, bool]:
        """IK for one arm's (optional) approach pose and final pose.

        Returns (approach_joints or None, final_joints, ok); ok is False when a pose is too far
        out of reach to move toward (a warning has been printed)."""
        pos_b0 = perturb_target_position(self._env, np.asarray(position, dtype=np.float64).reshape(3))
        quat_b0 = np.asarray(quaternion_wxyz, dtype=np.float64).reshape(4)
        quat_b0 = quat_b0 / np.linalg.norm(quat_b0)
        pos, quat_wxyz = self._to_arm_base(arm, pos_b0, quat_b0)
        rot = SciRotation.from_quat(quat_wxyz[[1, 2, 3, 0]])
        hand_target = pos + rot.apply(self._TCP_OFFSET)

        seed = self._arm_joints(arm)
        approach_joints = None
        if z_approach != 0.0:
            # Back off along the gripper's approach (tool z) axis, not world z.
            approach_target = hand_target + rot.apply(np.array([0.0, 0.0, -z_approach]))
            approach_joints, approach_err = self._solve_arm_ik(
                approach_target, quat_wxyz, seed, f"{label} (approach pose)"
            )
            seed = approach_joints
        joints, err = self._solve_arm_ik(hand_target, quat_wxyz, seed, label)
        ok = err <= self._IK_REFUSE_M and (approach_joints is None or approach_err <= self._IK_REFUSE_M)
        cfg = np.concatenate([joints, [0.04]])
        if arm == 0:
            self.cfg = cfg
        else:
            self.cfg_1 = cfg
        return approach_joints, joints, ok

    def _check_reached(self, arm: int, joints: np.ndarray, label: str) -> None:
        """Warn when the arm's hand ended far from where the commanded joints would put it."""
        pos, _ = self._hand_fk(np.concatenate([self._arm_joints(arm), [0.04]]))
        target, _ = self._hand_fk(np.concatenate([joints, [0.04]]))
        err = float(np.linalg.norm(pos - target))
        if err > self._REACH_TOL_M:
            print(
                f"WARNING {label}: arm {arm} stopped {err * 100:.1f} cm from the target "
                "(blocked by contact, or the motion did not finish)."
            )

    def goto_pose_arm0(
        self, position: np.ndarray, quaternion_wxyz: np.ndarray, z_approach: float = 0.0
    ) -> None:
        """Move arm 0's gripper (fingertip TCP) to a pose using inverse kinematics. Arm 1 holds still.
        IK is warm-started from the current joints; if the pose is out of reach a WARNING with
        the residual is printed (beyond 5 cm the arm does not move at all).

        Args:
            position: (3,) XYZ in meters, robot0 base frame: where the point between the
                fingertips should go (the same point get_arm0_gripper_pose reports).
            quaternion_wxyz: (4,) WXYZ unit quaternion, robot0 base frame.
            z_approach: (float) If non-zero, the arm first moves to a pre-pose z_approach meters
                back along the gripper's approach axis (its tool z axis, i.e. away from where
                the fingers point -- straight up for a top-down grasp, horizontal for a
                sideways one; NOT world z), then moves in to the requested pose. Default 0.0.
        Returns:
            None
        """
        approach, joints, ok = self._plan_arm(0, position, quaternion_wxyz, z_approach, "goto_pose_arm0")
        if not ok:
            return
        if approach is not None:
            self._env.move_to_joints_blocking(approach)
        self._env.move_to_joints_blocking(joints)
        self._check_reached(0, joints, "goto_pose_arm0")

    def open_gripper_arm0(self) -> None:
        """Open gripper fully for Arm 0 (robot0).
        Args:
            None
        Returns:
            None
        """
        self._env._set_gripper(1.0)
        for _ in range(40):
            self._env._step_once()

    def close_gripper_arm0(self) -> None:
        """Close gripper fully for Arm 0 (robot0).
        Args:
            None
        Returns:
            None
        """
        self._env._set_gripper(0.0)
        for _ in range(60):
            self._env._step_once()

    def goto_pose_arm1(
        self, position: np.ndarray, quaternion_wxyz: np.ndarray, z_approach: float = 0.0
    ) -> None:
        """Move arm 1's gripper (fingertip TCP) to a pose using inverse kinematics. Arm 0 holds still.
        IK is warm-started from the current joints; if the pose is out of reach a WARNING with
        the residual is printed (beyond 5 cm the arm does not move at all).

        Args:
            position: (3,) XYZ in meters, robot0 base frame (NOT arm 1's own base frame): where
                the point between the fingertips should go (the same point
                get_arm1_gripper_pose reports).
            quaternion_wxyz: (4,) WXYZ unit quaternion, robot0 base frame.
            z_approach: (float) If non-zero, the arm first moves to a pre-pose z_approach meters
                back along the gripper's approach axis (tool z axis, not world z), then moves
                in to the requested pose. Default 0.0.
        Returns:
            None
        """
        if not hasattr(self._env, "move_to_joints_blocking_arm1"):
            raise RuntimeError("Environment does not support Arm 1 control")
        approach, joints, ok = self._plan_arm(1, position, quaternion_wxyz, z_approach, "goto_pose_arm1")
        if not ok:
            return
        if approach is not None:
            self._env.move_to_joints_blocking_arm1(approach)
        self._env.move_to_joints_blocking_arm1(joints)
        self._check_reached(1, joints, "goto_pose_arm1")

    def open_gripper_arm1(self) -> None:
        """Open gripper fully for Arm 1 (robot1).
        Args:
            None
        Returns:
            None
        """
        if not hasattr(self._env, "_set_gripper_arm1"):
            raise RuntimeError("Environment does not support Arm 1 control")
        self._env._set_gripper_arm1(1.0)
        for _ in range(40):
            self._env._step_once()

    def close_gripper_arm1(self) -> None:
        """Close gripper fully for Arm 1 (robot1).
        Args:
            None
        Returns:
            None
        """
        if not hasattr(self._env, "_set_gripper_arm1"):
            raise RuntimeError("Environment does not support Arm 1 control")
        self._env._set_gripper_arm1(0.0)
        for _ in range(60):
            self._env._step_once()

    def goto_pose_both(
        self,
        position0: np.ndarray,
        quaternion_wxyz0: np.ndarray,
        position1: np.ndarray,
        quaternion_wxyz1: np.ndarray,
        z_approach: float = 0.0,
    ) -> None:
        """Move both grippers (fingertip TCPs) simultaneously using inverse kinematics.
        Use this while both arms hold the pot so they move together. If either pose is more
        than 5 cm out of reach, a WARNING is printed and neither arm moves.

        Args:
            position0: (3,) XYZ in meters for arm 0's TCP, robot0 base frame.
            quaternion_wxyz0: (4,) WXYZ unit quaternion for arm 0, robot0 base frame.
            position1: (3,) XYZ in meters for arm 1's TCP, robot0 base frame.
            quaternion_wxyz1: (4,) WXYZ unit quaternion for arm 1, robot0 base frame.
            z_approach: (float) If non-zero, both arms first move to pre-poses z_approach meters
                back along their own gripper approach (tool z) axes, not world z, then move in
                to the requested poses. Default 0.0.
        Returns:
            None
        """
        if not hasattr(self._env, "move_to_joints_blocking_both"):
            raise RuntimeError("Environment does not support simultaneous control")
        app0, joints0, ok0 = self._plan_arm(0, position0, quaternion_wxyz0, z_approach, "goto_pose_both (arm 0)")
        app1, joints1, ok1 = self._plan_arm(1, position1, quaternion_wxyz1, z_approach, "goto_pose_both (arm 1)")
        if not (ok0 and ok1):
            print("goto_pose_both: neither arm was moved.")
            return
        if app0 is not None and app1 is not None:
            self._env.move_to_joints_blocking_both(app0, app1)
        self._env.move_to_joints_blocking_both(joints0, joints1)
        self._check_reached(0, joints0, "goto_pose_both")
        self._check_reached(1, joints1, "goto_pose_both")
