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

# from capx.integrations.motion.pyroki_context import get_pyroki_context  # type: ignore
from capx.integrations.vision.sam2 import init_sam2
from capx.integrations.vision.sam3 import init_sam3, visualize_sam3_results
from capx.utils.camera_utils import obs_get_rgb
from capx.utils.depth_utils import depth_color_to_pointcloud, depth_to_pointcloud, depth_to_rgb
from capx.integrations.franka.common import (
    apply_tcp_offset,
    solve_ik_with_convergence,
    build_segmentation_map_from_sam2,
    close_gripper as _close_gripper,
    compute_bbox_indices,
    draw_boxes,
    open_gripper as _open_gripper,
    save_segmentation_debug,
    select_instance_from_box,
)
from capx.utils.visualization_utils import (
    draw_oriented_bounding_box,
    overlay_segmentation_masks,
)


# Perception / grasp guards (shared by get_object_pose and sample_grasp_pose).
# SAM3 picks its best mask even at near-zero score; correct but low-scoring queries exist
# ("square peg" scores 0.02-0.05 and is right 14/15), so a low score only warns. A mask
# covering a large part of the image is background (the table/floor), never an object.
_SEG_SCORE_WARN = 0.10
_MAX_MASK_FRACTION = 0.25
# GraspNet candidates are kept only if they approach within 45 deg of straight down and sit
# on the queried object (the hard-coded solvers filter the same way).
_MIN_GRASP_DOWN_COS = float(np.cos(np.deg2rad(45.0)))
_MAX_GRASP_OFF_OBJECT_M = 0.03


def _pick_sam3_result(results: list[dict], object_name: str) -> dict:
    """Best-scoring SAM3 result that is not a background-sized mask; prints the score."""
    if len(results) == 0:
        raise ValueError(f"No detections for '{object_name}'")
    order = np.argsort([-float(r["score"]) for r in results])
    for i in order:
        r = results[i]
        mask = np.asarray(r["mask"]).astype(bool)
        frac = float(mask.mean()) if mask.size else 0.0
        if frac > _MAX_MASK_FRACTION or not mask.any():
            continue
        score = float(r["score"])
        note = ""
        if score < _SEG_SCORE_WARN:
            note = (
                f" WARNING: low-confidence detection (score below {_SEG_SCORE_WARN:.2f}); "
                "it may be a different object than the one you described"
            )
        print(f"Detection for '{object_name}': score {score:.3f}, {int(mask.sum())} pixels.{note}")
        return r
    raise ValueError(
        f"No usable detection for '{object_name}': every mask covers most of the image "
        "(background, not an object). Try a different description."
    )


def _top_down_rotation_along(points_xy: np.ndarray) -> "vtf.SO3":
    """Straight-down gripper whose x axis lies along the long axis of the points (so the
    fingers, which close along gripper y, close across the object's narrow side).

    A parallel gripper at yaw t and t+180 deg grasps the same way; of the two, this picks
    gripper x pointing toward base +y. The plain top-down quaternion (0, 0, 1, 0) leaves
    joint 7 at about -2.3 rad, close to its +-2.9 limit, and rotating from there wraps the
    wrist and makes IK miss by several cm; yaws with x toward +y keep joint 7 within about
    -0.9 +- 1.4 rad (measured on nut_assembly)."""
    pts = np.asarray(points_xy, dtype=np.float64)
    axis = np.array([0.0, 1.0])
    if len(pts) >= 3:
        cov = np.cov((pts - pts.mean(axis=0)).T)
        evals, evecs = np.linalg.eigh(cov)
        if evals[-1] > 1.2 * max(evals[0], 1e-12):  # only when there is a clear long axis
            axis = evecs[:, -1]
    if axis[1] < 0 or (axis[1] == 0 and axis[0] > 0):
        axis = -axis
    gx = np.array([axis[0], axis[1], 0.0])
    gz = np.array([0.0, 0.0, -1.0])
    gy = np.cross(gz, gx)
    return vtf.SO3.from_matrix(np.column_stack([gx, gy, gz]))


def _to_base(points_cam: np.ndarray, cam_extr_tf: "vtf.SE3") -> np.ndarray:
    T = cam_extr_tf.as_matrix()
    return np.asarray(points_cam, dtype=np.float64) @ T[:3, :3].T + T[:3, 3]


def _oriented_box(o3d_points: "o3d.geometry.PointCloud") -> "o3d.geometry.OrientedBoundingBox":
    """OBB that survives degenerate clouds: a mask lying on one flat surface seen straight on
    gives exactly coplanar points, where Qhull fails (QH6154)."""
    try:
        return o3d_points.get_oriented_bounding_box()
    except RuntimeError:
        pass
    try:
        return o3d_points.get_oriented_bounding_box(robust=True)
    except RuntimeError:
        return o3d.geometry.OrientedBoundingBox.create_from_axis_aligned_bounding_box(
            o3d_points.get_axis_aligned_bounding_box()
        )


# ------------------------------- Control API ------------------------------
class FrankaControlApi(ApiBase):
    """Robot control helpers for Franka.

    Functions:
      - get_object_pose(object_name: str) -> (position: np.ndarray, quaternion_wxyz: np.ndarray):
      - sample_grasp_pose(object_name: str) -> (position: np.ndarray, quaternion_wxyz: np.ndarray):
      - goto_pose(position: np.ndarray, quaternion_wxyz: np.ndarray, z_approach: float = 0.0) -> None
      - open_gripper() -> None
      - close_gripper() -> None
    """

    def __init__(
        self,
        env: BaseEnv,
        tcp_offset: list[float] = [0.0, 0.0, -0.107],
        use_sam3: bool = True,
        real: bool = False,
        debug: bool = False,
    ) -> None:
        super().__init__(env)
        # Lazy-import to keep startup light
        self._TCP_OFFSET = np.array(tcp_offset, dtype=np.float64)
        # ctx = get_pyroki_context("panda_description", target_link_name="panda_hand")
        print("init franka control api")
        self.grasp_net_plan_fn = (
            init_contact_graspnet()
        )  # TODO: refactor this and use registered api instead
        print("init grasp net plan fn")
        self.use_sam3 = use_sam3
        self.debug = debug
        self.real = real
        if self.use_sam3:
            self.sam3_seg_fn = init_sam3()
            print("init sam3 seg fn")
        else:
            self.owl_vit_det_fn = init_owlvit(
                device="cuda"
            )  # TODO: refactor this and use registered api instead
            print("init owlvit det fn")
            self.sam2_seg_fn = init_sam2()
            print("init sam2 seg fn")
        # self._robot = ctx.robot
        # self._target_link_name = ctx.target_link_name
        # self._pks = pks
        self.ik_solve_fn = init_pyroki()
        self.cfg = None

    def functions(self) -> dict[str, Any]:
        fns = {
            "get_object_pose": self.get_object_pose,
            "sample_grasp_pose": self.sample_grasp_pose,
            "goto_pose": self.goto_pose,
            "open_gripper": self.open_gripper,
            "close_gripper": self.close_gripper,
            # "home_pose": self.home_pose,
            # "get_observation": self.get_observation,
        }
        if not self.real: # Only include home pose in simulation
            fns["home_pose"] = self.home_pose
        return fns

    # def get_observation(self) -> dict[str, Any]:
    #     """Get the observation of the environment.
    #     Returns:
    #         observation:
    #             A dictionary containing the observation of the environment.
    #             The dictionary contains the following keys:
    #             - ["robot_cartesian_pos"]: Current cartesian position of the robot as a numpy array of shape (7,), dtype float64.
    #                 - [0:3]: Position of the robot in the world frame.
    #                 - [3:7]: Quaternion of the robot in the world frame.
    #                 - [7]: Gripper position in metric units.
    #             - ["robot_joint_pos"]: Current joint position of the robot as a numpy array of shape (7,), dtype float64.
    #                 - [0:7]: Joint positions of the robot.
    #                 - [7]: Gripper position in metric units.
    #     """
    #     return self._env.get_observation()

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
        self, object_name: str, return_bbox_extent: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Get the pose of an object in the environment from a natural language description.
        The quaternion from get_object_pose may be unreliable, so disregard it and use the grasp pose quaternion OR (0, 0, 1, 0) wxyz as the gripper down orientation if using this for placement position.

        Args:
            object_name: The name of the object to get the pose of.
            return_bbox_extent:  Whether to also return the object's size along the robot base frame's x, y and z axes. Default is False.

        Returns:
            position: (3,) XYZ in meters, robot base frame: the centre of the object's visible points.
            quaternion_wxyz: (4,) WXYZ unit quaternion (unreliable, see above).
            bbox_extent: (3,) full size in meters along base-frame x, y, z, measured from the visible points only. If return_bbox_extent is False, returns None.
        Prints the detection score; a score below 0.10 is flagged as low confidence (it may be a different object).
        """
        self._log_step("get_object_pose", f"Detecting object **'{object_name}'** …")
        start_time = time.time()
        obs = self._env.get_observation()

        rbg_imgs = obs_get_rgb(obs)
        assert len(rbg_imgs.keys()) > 0, "No RGB images in obs"

        rgb = list(rbg_imgs.values())[0]
        self._log_step_update(images=rgb)

        depth = obs["robot0_robotview"]["images"]["depth"]

        # Debug image saves TODO: Remove this eventually, or add a debug mode branch
        # save depth image with colormap
        depth_img = depth_to_rgb(depth[:, :, 0])
        depth_img_out = Image.fromarray(depth_img)
        depth_img_out.save("depth_image.jpg")

        binary_map_nan_is_zero = (~np.isnan(depth[:, :, 0])).astype(int)

        if self.use_sam3:
            self._log_step("SAM3 Segmentation", f"Running SAM3 text-prompt segmentation for '{object_name}' …")
            results = self.sam3_seg_fn(rgb, text_prompt=object_name)
            scores = [result["score"] for result in results]
            best = _pick_sam3_result(results, object_name)

            box = best["box"]
            mask = best["mask"]

            if self.debug:
                visualize_sam3_results(
                    Image.fromarray(rgb),
                    object_name,
                    results,
                    output_dir=pathlib.Path("."),
                    show=False,
                )
            vis_masks = [r["mask"] for r in results if r.get("score", 0) > 0.05]
            if vis_masks:
                vis = overlay_segmentation_masks(rgb, vis_masks)
                self._log_step_update(text=f"Best detection score: {max(scores):.3f}", images=vis)
            else:
                self._log_step_update(text=f"Best detection score: {max(scores):.3f}")
            idxs = np.where(mask.flatten()[binary_map_nan_is_zero.flatten().astype(bool)].astype(bool))
        else:
            self._log_step("OWL-ViT Detection", f"Running OWL-ViT detection for '{object_name}' …")
            dets = self.owl_vit_det_fn(rgb, texts=[[object_name]])

            if len(dets) == 0:
                raise ValueError("No detections; environment constraints or model mismatch")

            boxes = [d["box"] for d in dets]
            labels = [d["label"] for d in dets]
            scores = [d["score"] for d in dets]

            box = boxes[np.argmax(scores)]
            self._log_step_update(text=f"Best detection: '{labels[np.argmax(scores)]}' score={max(scores):.3f}")

            if self.debug:
                img_out = _draw_boxes(
                    rgb, [box], [labels[np.argmax(scores)]], scores=[scores[np.argmax(scores)]]
                )
                out_file = pathlib.Path("owlvit_det.jpg")
                img_out.save(out_file)
                assert out_file.exists() and out_file.stat().st_size > 0

            # save segmentation image
            self._log_step("SAM2 Segmentation", "Running SAM2 segmentation on detected region …")
            segmentation = self._get_segmentation_map(obs, rgb, box=box)
            if self.debug:
                self._save_segmentation_debug(segmentation, pathlib.Path("segmentation_image.jpg"))

            queried_instance_idx, seg_crop = self._select_instance_from_box(segmentation, box)
            if self.debug:
                self._save_segmentation_debug(seg_crop, pathlib.Path("seg_crop_image.jpg"))

            # idxs = np.where(segmentation.flatten() == queried_instance_idx) # Old assumes there are no Nans in the depth map (happens in real ZED returns)
            idxs = np.where(
                segmentation.flatten()[binary_map_nan_is_zero.flatten().astype(bool)]
                == queried_instance_idx
            )

        # points = depth_to_pointcloud(depth[:, :, 0], obs["robot0_robotview"]["intrinsics"])[idxs]
        self._log_step("Point Cloud + OBB", "Computing oriented bounding box from depth point cloud …")
        points, color = depth_color_to_pointcloud(
            depth[:, :, 0], rgb, obs["robot0_robotview"]["intrinsics"]
        )

        o3d_points = o3d.geometry.PointCloud()
        o3d_points.points = o3d.utility.Vector3dVector(points[idxs])

        o3d_points, ind = o3d_points.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        if len(o3d_points.points) < 4:
            raise ValueError(
                f"'{object_name}' was detected but too few 3D points remain ({len(o3d_points.points)}); "
                "it may be occluded or out of view."
            )

        obb = _oriented_box(o3d_points)

        # Exposing these to the low level environment for viser
        self._env.cube_center = obb.center
        self._env.cube_rot = obb.R

        self._env.cube_points = points[idxs]
        self._env.cube_color = color[idxs]

        cam_extr_tf = vtf.SE3.from_rotation_and_translation(
            rotation=vtf.SO3(wxyz=obs["robot0_robotview"]["pose"][3:]),
            translation=obs["robot0_robotview"]["pose"][:3],
        )
        obb_tf = vtf.SE3.from_rotation_and_translation(
            rotation=vtf.SO3.from_matrix(obb.R), translation=obb.center
        )
        obb_tf_world = cam_extr_tf @ obb_tf

        elapsed = time.time() - start_time
        pos_str = np.array2string(obb_tf_world.wxyz_xyz[-3:], precision=4)
        self._log_step_update(text=f"Position: {pos_str} ({elapsed:.1f}s)")

        # print(f"get_object_pose in {time.time() - start_time} seconds")
        print(f"Object position for {object_name}: {obb_tf_world.wxyz_xyz[-3:]}")
        print(f"Object quaternion wxyz for {object_name}: {obb_tf_world.wxyz_xyz[:4]}")
        if return_bbox_extent:
            # Extent along the robot base frame's x, y, z axes (2nd-98th percentile of the
            # object's visible points), not along the OBB's own arbitrary axes. Only surfaces
            # the camera sees contribute, so a partly hidden object reads smaller.
            pts_base = _to_base(np.asarray(o3d_points.points), cam_extr_tf)
            extent = np.percentile(pts_base, 98, axis=0) - np.percentile(pts_base, 2, axis=0)
            print(f"Object extent (base-frame x, y, z) for {object_name}: {extent}")
            return obb_tf_world.wxyz_xyz[-3:], obb_tf_world.wxyz_xyz[:4], extent
        else:
            return obb_tf_world.wxyz_xyz[-3:], obb_tf_world.wxyz_xyz[:4], None

    def sample_grasp_pose(self, object_name: str) -> tuple[np.ndarray, np.ndarray]:
        """Sample a grasp pose for an object in the environment from a natural language description.
        Do use the grasp sample quaternion from sample_grasp_pose.
        Only grasps that approach within 45 degrees of straight down and lie on the described object are considered; if none exist, a straight-down grasp at the object's visible centre is returned. The choice is printed.

        Args:
            object_name: The name of the object to sample a grasp pose for.

        Returns:
            position: (3,) XYZ in meters, robot base frame.
            quaternion_wxyz: (4,) WXYZ unit quaternion.
        """
        self._log_step("sample_grasp_pose", f"Planning grasp for **'{object_name}'** …")
        start_time = time.time()
        obs = self._env.get_observation()

        rbg_imgs = obs_get_rgb(obs)
        assert len(rbg_imgs.keys()) > 0, "No RGB images in obs"

        rgb = list(rbg_imgs.values())[0]
        self._log_step_update(images=rgb)

        depth = obs["robot0_robotview"]["images"]["depth"]

        # Debug image saves TODO: Remove this eventually, or add a debug mode branch
        # save depth image with colormap
        depth_img = depth_to_rgb(depth[:, :, 0])
        depth_img_out = Image.fromarray(depth_img)
        depth_img_out.save("depth_image.jpg")

        binary_map_nan_is_zero = (~np.isnan(depth[:, :, 0])).astype(int)

        if self.use_sam3:
            self._log_step("SAM3 Segmentation", f"Running SAM3 for grasp target '{object_name}' …")
            results = self.sam3_seg_fn(rgb, text_prompt=object_name)
            scores = [result["score"] for result in results]
            best = _pick_sam3_result(results, object_name)

            box = best["box"]
            segmentation = np.asarray(best["mask"])[:, :, None]

            if self.debug:
                visualize_sam3_results(
                    Image.fromarray(rgb),
                    object_name,
                    results,
                    output_dir=pathlib.Path("."),
                    show=False,
                )
            vis_masks = [r["mask"] for r in results if r.get("score", 0) > 0.05]
            if vis_masks:
                vis = overlay_segmentation_masks(rgb, vis_masks)
                self._log_step_update(text=f"Best detection score: {max(scores):.3f}", images=vis)
            else:
                self._log_step_update(text=f"Best detection score: {max(scores):.3f}")
            idxs = np.where(segmentation.flatten()[binary_map_nan_is_zero.flatten().astype(bool)].astype(bool))
            queried_instance_idx = 1
        else:
            self._log_step("OWL-ViT Detection", f"Running OWL-ViT for grasp target '{object_name}' …")
            dets = self.owl_vit_det_fn(rgb, texts=[[object_name]])

            if len(dets) == 0:
                raise ValueError("No detections; environment constraints or model mismatch")

            boxes = [d["box"] for d in dets]
            labels = [d["label"] for d in dets]
            scores = [d["score"] for d in dets]

            box = boxes[np.argmax(scores)]
            self._log_step_update(text=f"Best detection: '{labels[np.argmax(scores)]}' score={max(scores):.3f}")

            if self.debug:
                img_out = _draw_boxes(
                    rgb, [box], [labels[np.argmax(scores)]], scores=[scores[np.argmax(scores)]]
                )
                out_file = pathlib.Path("owlvit_det.jpg")
                img_out.save(out_file)
                assert out_file.exists() and out_file.stat().st_size > 0

            # save segmentation image
            self._log_step("SAM2 Segmentation", "Running SAM2 segmentation for grasp mask …")
            segmentation = self._get_segmentation_map(obs, rgb, box=box)
            if self.debug:
                self._save_segmentation_debug(segmentation, pathlib.Path("segmentation_image.jpg"))

            queried_instance_idx, seg_crop = self._select_instance_from_box(segmentation, box)
            if self.debug:
                self._save_segmentation_debug(seg_crop, pathlib.Path("seg_crop_image.jpg"))

            # idxs = np.where(segmentation.flatten() == queried_instance_idx) # Old assumes there are no Nans in the depth map (happens in real ZED returns)
            idxs = np.where(
                segmentation.flatten()[binary_map_nan_is_zero.flatten().astype(bool)]
                == queried_instance_idx
            )

        # points = depth_to_pointcloud(depth[:, :, 0], obs["robot0_robotview"]["intrinsics"])[idxs]
        points, color = depth_color_to_pointcloud(
            depth[:, :, 0], rgb, obs["robot0_robotview"]["intrinsics"]
        )

        self._env.cube_points = points[idxs]
        self._env.cube_color = color[idxs]

        self._log_step("Contact GraspNet", "Running grasp candidate planning …")
        cam_extr_tf = vtf.SE3.from_rotation_and_translation(
            rotation=vtf.SO3(wxyz=obs["robot0_robotview"]["pose"][3:]),
            translation=obs["robot0_robotview"]["pose"][:3],
        )
        object_pts_base = _to_base(points[idxs], cam_extr_tf)
        try:
            grasp_poses, grasp_scores, contact_pts = self.grasp_net_plan_fn(
                depth[:, :, 0],
                obs["robot0_robotview"]["intrinsics"],
                segmentation[:, :, 0],
                queried_instance_idx,
                # local_regions=False,
            )
        except Exception as exc:  # GraspNet raises on some empty/degenerate inputs
            print(f"GraspNet failed for '{object_name}' ({exc!r})")
            grasp_poses, grasp_scores, contact_pts = np.zeros((0, 4, 4)), np.zeros(0), None
        grasp_poses = np.asarray(grasp_poses, dtype=np.float64).reshape(-1, 4, 4)
        grasp_scores = np.asarray(grasp_scores, dtype=np.float64).reshape(-1)
        self._env.grasp_sample, self._env.grasp_scores, self._env.grasp_contact_pts = (
            grasp_poses, grasp_scores, contact_pts
        )

        # Keep candidates that approach from roughly above and sit on the queried object.
        tip = vtf.SE3.from_translation(np.array([0, 0, 0.12]))
        kept: list[tuple[float, "vtf.SE3", float]] = []
        for pose_cam, score in zip(grasp_poses, grasp_scores):
            if not (np.isfinite(pose_cam).all() and np.isfinite(score)):
                continue
            pose_base = cam_extr_tf @ vtf.SE3.from_matrix(pose_cam) @ tip
            down = float(-pose_base.rotation().as_matrix()[2, 2])
            if down < _MIN_GRASP_DOWN_COS:
                continue
            if len(object_pts_base):
                off = float(np.min(np.linalg.norm(object_pts_base[:, :2] - pose_base.translation()[:2], axis=1)))
                if off > _MAX_GRASP_OFF_OBJECT_M:
                    continue
            kept.append((float(score), pose_base, down))

        n_candidates = len(grasp_scores)
        if kept:
            best_score, grasp_sample_tf_world, down = max(kept, key=lambda k: k[0])
            note = (
                f"{n_candidates} candidates, {len(kept)} approach from above on the object; "
                f"chose score {best_score:.3f}, {np.degrees(np.arccos(np.clip(down, -1, 1))):.0f} deg from vertical"
            )
        else:
            if len(object_pts_base) == 0:
                raise ValueError(f"No 3D points for '{object_name}'; cannot plan a grasp")
            top = float(np.percentile(object_pts_base[:, 2], 98))
            bottom = float(np.percentile(object_pts_base[:, 2], 2))
            centre = np.array([
                float(np.median(object_pts_base[:, 0])),
                float(np.median(object_pts_base[:, 1])),
                top - min(0.02, max(top - bottom, 0.0) / 2.0),
            ])
            grasp_sample_tf_world = vtf.SE3.from_rotation_and_translation(
                rotation=_top_down_rotation_along(object_pts_base[:, :2]), translation=centre
            )
            best_score = 0.0
            note = (
                f"{n_candidates} candidates, none approach from above on the object; "
                "using a straight-down grasp at the object's visible centre"
            )
        print(f"Grasp for '{object_name}': {note}")
        self._env.grasp_sample_tf = cam_extr_tf.inverse() @ grasp_sample_tf_world

        elapsed = time.time() - start_time
        pos_str = np.array2string(grasp_sample_tf_world.wxyz_xyz[-3:], precision=4)
        self._log_step_update(
            text=f"{note}\nGrasp position: {pos_str} ({elapsed:.1f}s)"
        )

        # print(f"sample_grasp_pose in {time.time() - start_time} seconds")
        print(f"Grasp sample position for {object_name}: {grasp_sample_tf_world.wxyz_xyz[-3:]}")
        print(
            f"Grasp sample quaternion wxyz for {object_name}: {grasp_sample_tf_world.wxyz_xyz[:4]}"
        )
        return grasp_sample_tf_world.wxyz_xyz[-3:], grasp_sample_tf_world.wxyz_xyz[:4]

    def goto_pose(
        self, position: np.ndarray, quaternion_wxyz: np.ndarray, z_approach: float = 0.0
    ) -> None:
        """Go to pose using Inverse Kinematics.
        There is no need to call a second goto_pose with the same position and quaternion_wxyz after calling it with z_approach.
        Args:
            position: (3,) XYZ in meters, robot base frame (the frame every pose from these APIs uses).
            quaternion_wxyz: (4,) WXYZ unit quaternion.
            z_approach: (float) Approach distance in meters. The robot first goes to a point z_approach meters back from the target along the gripper's own pointing (tool z) axis, then moves straight in to the target. For a gripper pointing straight down this is a point directly above the target; for a tilted gripper the approach is tilted too. Default is 0.0.
        Returns:
            None
        """
        pos_str = np.array2string(np.asarray(position), precision=4)
        approach_info = f" (z_approach={z_approach:.3f})" if z_approach != 0.0 else ""
        self._log_step("goto_pose", f"Moving to position {pos_str}{approach_info} …")

        pos = perturb_target_position(self._env, np.asarray(position, dtype=np.float64).reshape(3))
        quat_wxyz = np.asarray(quaternion_wxyz, dtype=np.float64).reshape(4)
        # Align with legacy env: apply TCP offset in end-effector frame
        quat_xyzw = np.array(
            [quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]], dtype=np.float64
        )
        rot = SciRotation.from_quat(quat_xyzw)
        offset_pos = pos + rot.apply(self._TCP_OFFSET)

        if self.real:
            quat_wxyz = (vtf.SO3(wxyz=quat_wxyz) @ vtf.SO3.from_rpy_radians(0.0, 0.0, np.pi/4+np.pi/2)).wxyz

        if (
            z_approach != 0.0
        ):  # If z_approach is not 0.0, approach the object from above by z_approach meters
            z_offset_pos = offset_pos + rot.apply(np.array([0, 0, -z_approach]))

            self.cfg = self._solve_ik(quat_wxyz, z_offset_pos)
            joints_z_offset = np.asarray(self.cfg[:-1], dtype=np.float64).reshape(7)
            self._env.move_to_joints_blocking(joints_z_offset)

        self.cfg = self._solve_ik(quat_wxyz, offset_pos)
        joints = np.asarray(self.cfg[:-1], dtype=np.float64).reshape(7)
        self._env.move_to_joints_blocking(joints)
        err = self._flange_error(offset_pos)
        # The warm-started IK can settle on a wrist branch that stops several cm short of far,
        # low targets (e.g. over the nut_assembly peg). Re-solve from other starts and keep
        # whichever lands closest, as the hard-coded solvers do.
        if not self.real and err is not None and err > self._GOTO_TOL_M:
            best = (err, self.cfg)
            for seed_cfg in (None, self._HOME_CFG):
                cfg = solve_ik_with_convergence(
                    self.ik_solve_fn, quat_wxyz, offset_pos,
                    None if seed_cfg is None else np.append(seed_cfg, 0.04), max_iters=8,
                )
                self._env.move_to_joints_blocking(np.asarray(cfg[:-1], dtype=np.float64).reshape(7))
                e = self._flange_error(offset_pos)
                if e is not None and e < best[0]:
                    best = (e, cfg)
                if e is not None and e <= self._GOTO_TOL_M:
                    break
            if best[1] is not cfg:
                self._env.move_to_joints_blocking(np.asarray(best[1][:-1], dtype=np.float64).reshape(7))
            err, self.cfg = best
        if err is not None and err > self._GOTO_TOL_M:
            print(
                f"WARNING: goto_pose ended {err * 100:.1f} cm from the requested pose "
                "(the target may be out of reach or blocked)."
            )
        self._log_step_update(text="Motion complete.")

    def _solve_ik(self, quat_wxyz: np.ndarray, flange_pos: np.ndarray) -> np.ndarray:
        """IK for the flange pose. In simulation it iterates the solver from the last solution
        until it converges: one warm-started solve can stop several cm short for targets far
        from the previous pose (e.g. 7 cm short at x = 0.77 m)."""
        if self.real:
            return self.ik_solve_fn(target_pose_wxyz_xyz=np.concatenate([quat_wxyz, flange_pos]))
        return solve_ik_with_convergence(self.ik_solve_fn, quat_wxyz, flange_pos, self.cfg, max_iters=8)

    _GOTO_TOL_M = 0.015
    _HOME_CFG = np.array([-2.95353726e-02, 1.69197371e-01, 2.39244731e-03, -2.64089311e00,
                          -2.01237851e-03, 2.94565778e00, 8.31390616e-01])

    def _flange_error(self, flange_pos: np.ndarray) -> float | None:
        """Distance from the requested flange position to where the arm actually is."""
        if self.real:
            return None
        try:
            actual = np.asarray(self._env.get_observation()["robot_cartesian_pos"][:3], dtype=np.float64)
        except Exception:
            return None
        return float(np.linalg.norm(actual - flange_pos))

    def home_pose(self) -> None:
        """
        Move the robot to a safe home pose.
        Args:
            None
        Returns:
            None
        """
        self._log_step("home_pose", "Moving robot to home configuration …")

        # joints = np.array([0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.8])
        joints = np.array(
            [
                -2.95353726e-02,
                1.69197371e-01,
                2.39244731e-03,
                -2.64089311e00,
                -2.01237851e-03,
                2.94565778e00,
                8.31390616e-01,
            ]
        )
        self._env.move_to_joints_blocking(joints)
        self._log_step_update(text="Home position reached.")

    def open_gripper(self) -> None:
        """Open gripper fully.

        Args:
            None
        """
        self._log_step("open_gripper", "Opening gripper …")
        _open_gripper(self._env, steps=30)
        self._log_step_update(text="Gripper opened.")

    def close_gripper(self) -> None:
        """Close gripper fully.

        Args:
            None
        """
        self._log_step("close_gripper", "Closing gripper …")
        _close_gripper(self._env, steps=30)
        self._log_step_update(text="Gripper closed.")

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
