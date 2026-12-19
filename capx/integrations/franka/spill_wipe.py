import pathlib
import time
from typing import Any

import numpy as np
from capx.envs.simulators.variant_action_noise import perturb_target_position
import open3d as o3d
import viser.transforms as vtf
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation as SciRotation

from capx.envs.base import (
    BaseEnv,
)
from capx.integrations.motion import pyroki_snippets as pks  # type: ignore
from capx.integrations.base_api import ApiBase
from capx.integrations.vision.graspnet import init_contact_graspnet
from capx.integrations.vision.owlvit import init_owlvit
from capx.integrations.motion.pyroki import init_pyroki
from capx.integrations.motion.pyroki_context import get_pyroki_context  # type: ignore
from capx.integrations.vision.sam2 import init_sam2
from capx.integrations.franka.common import (
    apply_tcp_offset,
    build_segmentation_map_from_sam2,
    compute_bbox_indices,
    draw_boxes,
    save_segmentation_debug,
    select_instance_from_box,
)
from capx.integrations.vision.sam3 import init_sam3, visualize_sam3_results
from capx.utils.camera_utils import obs_get_rgb
from capx.utils.depth_utils import (
    deproject_pixel_to_camera,
    depth_color_to_pointcloud,
    depth_to_pointcloud,
    depth_to_rgb,
)


# Table-top filter for get_object_pose, robot base frame. The Wipe table top is at z = -0.022 m
# and spans x 0.21..0.71 m, |y| <= 0.40 m (0.06 m less in x/y under robot_position_shift); the
# window is loose in x/y, tight in z (floor detections sit at z ~ -0.92 m, the table edge below -0.026).
_TABLE_TOP_Z = -0.022
_TABLE_X_RANGE = (0.10, 0.80)
_TABLE_Y_ABS_MAX = 0.50
_TABLE_Z_BAND = (_TABLE_TOP_Z - 0.004, _TABLE_TOP_Z + 0.08)  # not below the top: its edge faces are not "on" it
_MIN_TABLE_PIXELS = 30
_MIN_TABLE_FRACTION = 0.5
# SAM3 scores for the dirt are often well below this even when the mask is right (0.01-0.7
# on fresh scenes), so a low score only warns; the on-table check is what rejects bad masks.
_LOW_SCORE = 0.1
# Further on-table detections merged into the result (a second dirt cluster): score >= this
# fraction of the best one's and at most this fraction of their pixels already covered.
_EXTRA_PATCH_SCORE_RATIO = 0.5
_EXTRA_PATCH_MAX_OVERLAP = 0.2
_BARE_TABLE_RGB_DIST = 40.0  # 0-255 RGB; table-coloured masks measured at 0-22


def _on_table(points: np.ndarray) -> np.ndarray:
    """(N,) bool: points (N, 3) in the robot base frame lying on/just above the table top."""
    return (
        (points[:, 0] > _TABLE_X_RANGE[0])
        & (points[:, 0] < _TABLE_X_RANGE[1])
        & (np.abs(points[:, 1]) < _TABLE_Y_ABS_MAX)
        & (points[:, 2] > _TABLE_Z_BAND[0])
        & (points[:, 2] < _TABLE_Z_BAND[1])
    )


def _is_bare_table(points: np.ndarray, rgb: np.ndarray, table_rgb: np.ndarray) -> bool:
    """A detection that is the table top itself: flat on it (dirt markers stand ~6 mm proud;
    their masks have a median z ~ -0.016) and coloured like it (mean RGB within
    _BARE_TABLE_RGB_DIST of the table's; dirt is ~390 away, spill_spread's yellow region ~150).
    SAM3 returns such masks when asked for dirt after everything has been wiped."""
    flat = np.median(points[:, 2]) < _TABLE_TOP_Z + 0.003
    return bool(flat and np.linalg.norm(rgb.mean(axis=0) - table_rgb) < _BARE_TABLE_RGB_DIST)


# ------------------------------- Control API ------------------------------
class FrankaControlSpillWipeApi(ApiBase):
    """Robot control helpers for Franka.

    Functions:
      - get_object_pose(object_name: str, return_bbox_extent: bool = False)
            -> (position, quaternion_wxyz, extent | None)
      - goto_pose(position: np.ndarray, quaternion_wxyz: np.ndarray, z_approach: float = 0.0) -> None
    All in the robot base frame.
    """

    def __init__(
        self,
        env: BaseEnv,
        tcp_offset: list[float] = [0.0, 0.0, -0.107],
        use_sam3: bool = True,
        debug: bool = False,
    ) -> None:
        super().__init__(env)
        # Lazy-import to keep startup light
        self._TCP_OFFSET = np.array(tcp_offset, dtype=np.float64)
        # ctx = get_pyroki_context("panda_description", target_link_name="panda_hand")
        print("init franka control api")
        # self._robot = ctx.robot
        # self._target_link_name = ctx.target_link_name
        # self._pks = pks
        self.ik_solve_fn = init_pyroki()
        self.cfg = None
        self.use_sam3 = use_sam3
        self.debug = debug
        if self.use_sam3:
            self.sam3_seg_fn = init_sam3()
            print("init sam3 seg fn")
        else:
            self.owl_vit_det_fn = init_owlvit(device="cuda")
            print("init owlvit det fn")
            self.sam2_seg_fn = init_sam2()
            print("init sam2 seg fn")

    def functions(self) -> dict[str, Any]:
        fns = {
            "get_object_pose": self.get_object_pose,
            "goto_pose": self.goto_pose,
        }
        return fns

    def _get_segmentation_map(
        self, obs: dict[str, Any], rgb: np.ndarray, box: list[float] = None
    ) -> np.ndarray:
        return build_segmentation_map_from_sam2(
            self.sam2_seg_fn, rgb, obs["robot0_robotview"]["images"], box=box
        )

    def _save_segmentation_debug(self, segmentation: np.ndarray, path: pathlib.Path) -> None:
        save_segmentation_debug(segmentation, path)

    def _compute_bbox_indices(
        self, box: list[float], shape: tuple[int, int]
    ) -> tuple[int, int, int, int]:
        return compute_bbox_indices(box, shape)

    def _select_instance_from_box(
        self, segmentation: np.ndarray, box: list[float]
    ) -> tuple[int, np.ndarray]:
        return select_instance_from_box(segmentation, box)

    def get_object_pose(
        self, object_name: str, return_bbox_extent: bool = False, separate_patches: bool = False
    ) -> Any:
        """Locate something lying on the table (e.g. "dirt") from a short natural-language description.

        All coordinates are in the robot base frame (the same frame goto_pose takes): +x points
        away from the robot across the table, +z up; the table top is at z = -0.022 m.
        Only detections lying on the table top are accepted (detections on the floor, the robot
        or the background are rejected); separate patches of it (e.g. two clusters of dirt) are
        merged (unless separate_patches=True), and each patch's bounds are printed. The returned extents are robust (1st-99th
        percentile) bounds of the detected points, axis-aligned in the robot base frame.
        Prints the detection score and the result. The arm and sponge hide what is under them:
        move them clear of the table (e.g. to (0.3, 0.0, 0.15)) before looking again.

        Args:
            object_name: Short description of what to find, e.g. "dirt".
            return_bbox_extent: Whether to also return the axis-aligned extent. Default is False.
            separate_patches: If True, return a list with one (position, quaternion_wxyz,
                bbox_extent) tuple per separate patch found (best first) instead of one merged
                tuple. Default is False.

        Returns (a list of such tuples if separate_patches=True):
            position: (3,) XYZ in meters, centre of the detected region (z ~ the table top).
            quaternion_wxyz: (4,) always (1, 0, 0, 0): the extent is axis-aligned. Do not use it as
                the sponge orientation; use the downward-facing (0, 0, 1, 0).
            bbox_extent: (3,) full side lengths in meters along x, y, z (the region spans
                position +- extent / 2). None if return_bbox_extent is False.

        Raises:
            ValueError: nothing matching object_name was found on the table (e.g. all the dirt
                has been wiped: wiped spots disappear).
        """
        start_time = time.time()
        # Motion steps skip rendering when no video frame is due; without this the image can
        # predate the last moves (and still show dirt that has been wiped since).
        refresh = getattr(self._env, "refresh_images_if_stale", None)
        if callable(refresh):
            refresh()
        obs = self._env.get_observation()

        rbg_imgs = obs_get_rgb(obs)
        assert len(rbg_imgs.keys()) > 0, "No RGB images in obs"

        rgb = list(rbg_imgs.values())[0]
        camera = obs["robot0_robotview"]
        depth = camera["images"]["depth"][:, :, 0]

        if self.debug:
            Image.fromarray(depth_to_rgb(depth)).save("depth_image.jpg")

        # Every pixel as a point in the robot base frame (camera pose_mat is base-relative).
        points_cam, color = depth_color_to_pointcloud(depth, rgb, camera["intrinsics"])
        pose_mat = np.asarray(camera["pose_mat"], dtype=np.float64)
        points = points_cam @ pose_mat[:3, :3].T + pose_mat[:3, 3]
        valid = np.isfinite(depth.reshape(-1)) & np.isfinite(points).all(axis=1)
        on_table = valid & _on_table(points)
        rgb_flat = np.asarray(rgb, dtype=np.float64).reshape(-1, 3)
        table_level = on_table & (points[:, 2] < _TABLE_TOP_Z + 0.003)
        table_rgb = np.median(rgb_flat[table_level], axis=0) if table_level.any() else np.full(3, np.inf)

        candidates: list[tuple[float, np.ndarray]] = []  # (score, HxW bool mask)
        if self.use_sam3:
            results = self.sam3_seg_fn(rgb, text_prompt=object_name)
            if len(results) == 0:
                raise ValueError(f"No SAM3 detections for {object_name!r}")
            if self.debug:
                visualize_sam3_results(
                    Image.fromarray(rgb),
                    object_name,
                    results,
                    output_dir=pathlib.Path("."),
                    show=False,
                )
            candidates = [(float(r["score"]), np.asarray(r["mask"], dtype=bool)) for r in results]
        else:
            dets = self.owl_vit_det_fn(rgb, texts=[[object_name]])
            if len(dets) == 0:
                raise ValueError(f"No OWL-ViT detections for {object_name!r}")
            for det in sorted(dets, key=lambda d: -d["score"])[:5]:
                segmentation = self._get_segmentation_map(obs, rgb, box=det["box"])
                instance_idx, _ = self._select_instance_from_box(segmentation, det["box"])
                candidates.append((float(det["score"]), segmentation == instance_idx))

        # Detections that lie (mostly) on the table top, best score first. The highest-scoring
        # one is the target; other on-table detections scoring at least half as well that do not
        # overlap it are further patches of the same thing (e.g. dirt in two clusters) and are
        # merged in. Lower-scoring on-table masks are sub-parts of it or the bare table.
        accepted: list[tuple[float, np.ndarray]] = []
        best_rejected: tuple[float, float] | None = None  # (score, median z) of the best off-table one
        saw_bare_table = False
        for score, mask in sorted(candidates, key=lambda c: -c[0]):
            in_mask = mask.reshape(-1) & valid
            n_mask = int(in_mask.sum())
            if n_mask == 0:
                continue
            keep = in_mask & on_table
            n_keep = int(keep.sum())
            if n_keep < _MIN_TABLE_PIXELS or n_keep < _MIN_TABLE_FRACTION * n_mask:
                if best_rejected is None and not accepted:
                    best_rejected = (score, float(np.median(points[in_mask, 2])))
                continue
            if _is_bare_table(points[keep], rgb_flat[keep], table_rgb):
                saw_bare_table = True
                continue
            if not accepted:
                accepted.append((score, keep))
                continue
            if score < _EXTRA_PATCH_SCORE_RATIO * accepted[0][0]:
                break
            union = np.logical_or.reduce([m for _, m in accepted])
            if (keep & union).sum() <= _EXTRA_PATCH_MAX_OVERLAP * n_keep and n_keep <= 3 * accepted[0][1].sum():
                accepted.append((score, keep))
        if not accepted:
            detail = (
                f" (best detection: score {best_rejected[0]:.3f}, median z {best_rejected[1]:+.3f} m, "
                "i.e. not on the table top)"
                if best_rejected is not None
                else ""
            )
            if saw_bare_table:
                detail = " (only the bare table top matched: none is visible)"
            raise ValueError(f"No detection of {object_name!r} on the table{detail}")
        score = accepted[0][0]
        keep = np.logical_or.reduce([m for _, m in accepted])
        if len(accepted) > 1:
            for i, (patch_score, patch) in enumerate(accepted):
                q = points[patch]
                print(
                    f"get_object_pose({object_name!r}): patch {i + 1}/{len(accepted)} (score {patch_score:.3f}): "
                    f"x [{np.quantile(q[:, 0], 0.01):.3f}, {np.quantile(q[:, 0], 0.99):.3f}], "
                    f"y [{np.quantile(q[:, 1], 0.01):.3f}, {np.quantile(q[:, 1], 0.99):.3f}]"
                )
        low_note = " (low SAM3 score, but the detection lies on the table top)" if score < _LOW_SCORE else ""

        table_points = points[keep]
        self._env.cube_points = table_points
        self._env.cube_color = color[keep]

        def box(region: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            lo = np.quantile(region, 0.01, axis=0)
            hi = np.quantile(region, 0.99, axis=0)
            center = np.array([(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, np.median(region[:, 2])])
            return center, np.maximum(hi - lo, 0.001), lo, hi

        center, extent, lo, hi = box(table_points)
        quat_wxyz = np.array([1.0, 0.0, 0.0, 0.0])

        self._env.cube_center = center
        self._env.cube_rot = np.eye(3)

        print(
            f"get_object_pose({object_name!r}): score {score:.3f}{low_note}, {len(table_points)} table pixels, "
            f"x [{lo[0]:.3f}, {hi[0]:.3f}], y [{lo[1]:.3f}, {hi[1]:.3f}], z {center[2]:.3f} "
            f"({time.time() - start_time:.1f}s)"
        )
        if separate_patches:
            patches = []
            for _, patch in accepted:
                patch_center, patch_extent, _, _ = box(points[patch])
                patches.append((patch_center, quat_wxyz.copy(), patch_extent if return_bbox_extent else None))
            return patches
        return center, quat_wxyz, (extent if return_bbox_extent else None)

    def goto_pose(
        self, position: np.ndarray, quaternion_wxyz: np.ndarray, z_approach: float = 0.0
    ) -> None:
        """Move the sponge to a pose using inverse kinematics (robot base frame, the same frame
        get_object_pose returns; +z up, table top at z = -0.022 m).

        `position` is the tool point, which sits 0.022 m above the sponge's wiping face when the
        sponge faces down: commanding z = 0.0 puts the face just on the table top, z = -0.005
        presses it ~2 mm into the table (good for wiping), lower tilts the sponge and wipes less,
        and z > 0.0 hovers above the table and wipes nothing.

        Each call runs at most 10 control steps (0.5 s of simulated time), whether or not the
        target is reached; the arm covers about 80% of a lateral move per call, so keep
        successive targets <= ~3 cm apart while wiping. The whole episode is 4000 control steps
        (~400 goto_pose calls); after that every further motion raises an error.

        Args:
            position: (3,) XYZ in meters.
            quaternion_wxyz: (4,) WXYZ unit quaternion; (0, 0, 1, 0) faces the sponge down.
            z_approach: If nonzero, first move to position + (0, 0, z_approach), i.e. z_approach
                meters straight above the target (along +z of the robot base frame), then to the
                target itself. One call; no need to repeat it without z_approach. Default 0.0.
        Returns:
            None
        """
        pos_str = np.array2string(np.asarray(position, dtype=np.float64), precision=4)
        approach_info = f" (z_approach={z_approach:.3f})" if z_approach != 0.0 else ""
        self._log_step("goto_pose", f"Moving to position {pos_str}{approach_info}")

        pos = perturb_target_position(self._env, np.asarray(position, dtype=np.float64).reshape(3))
        quat_wxyz = np.asarray(quaternion_wxyz, dtype=np.float64).reshape(4)
        quat_xyzw = np.array(
            [quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]], dtype=np.float64
        )
        rot = SciRotation.from_quat(quat_xyzw)

        targets = [pos]
        if z_approach != 0.0:
            targets.insert(0, pos + np.array([0.0, 0.0, float(z_approach)]))
        for target in targets:
            offset_pos = target + rot.apply(self._TCP_OFFSET)
            if self.cfg is None:
                self.cfg = self.ik_solve_fn(
                    target_pose_wxyz_xyz=np.concatenate([quat_wxyz, offset_pos]),
                )
            else:
                self.cfg = self.ik_solve_fn(
                    target_pose_wxyz_xyz=np.concatenate([quat_wxyz, offset_pos]),
                    prev_cfg=self.cfg,
                )
            joints = np.asarray(self.cfg[:-1], dtype=np.float64).reshape(7)
            self._env.move_to_joints_blocking(joints)

    def breakpoint_code_block(self) -> None:
        """Call this function to mark a significant checkpoint where you want to evaluate progress and potentially regenerate the remaining code.

        Args:
            None
        """
        return None


def _draw_boxes(
    rgb: np.ndarray, boxes: list[list[float]], labels: list[str], scores: list[float] | None = None
) -> Image.Image:
    return draw_boxes(rgb, boxes, labels, scores)
