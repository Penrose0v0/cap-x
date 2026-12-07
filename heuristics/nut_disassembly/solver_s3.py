"""Deterministic S3 solver for ``nut_disassembly`` (the reverse of ``nut_assembly``).

The square nut starts seated on the square peg. The pipeline reuses the nut_assembly S3
solver's RGB-D geometry (inlined below by the static-solver stub):

    RGB-D -> table plane -> peg top (task ROI) -> nut ring around the peg -> handle axis
          -> top-down handle grasp -> straight lift in small steps -> carry towards the
          robot -> lower to just above the table -> release -> retract straight up

Only the reduced S3 API is used; no simulator state, no language model. GraspNet is not
used: the handle of a seated nut sits 1-6 cm from a 13 cm peg, and the analytic top-down
handle grasp (the nut_assembly solver's fallback), moved 1 cm out along the handle, keeps
the hand clear of it.
"""

from __future__ import annotations

import math
import os
from typing import Any, NamedTuple

import numpy as np
from heuristics.common import *  # noqa: F401,F403 -- inlined by static_solver_server
from heuristics.nut_assembly.solver_s3 import *  # noqa: F401,F403 -- inlined by static_solver_server


class DisassemblySpec(NamedTuple):
    """Task-known geometry of one seated nut/peg pair (base-frame ROIs, handle layout) and
    where to put the nut down, relative to its peg. solver_s3_hard.py adds the round pair."""

    name: str
    peg_x_range: tuple[float, float]
    peg_y_range: tuple[float, float]
    handle_center_offset: float  # hole centre -> handle centre along the nut's +X
    grasp_offset: float  # hole centre -> grasp point along +X (outer half of the handle)
    tip_radius_range: tuple[float, float]  # handle points beyond the ring's corners
    tip_to_grasp: float  # median of those points -> grasp point, along -X
    place_offset_xy: tuple[float, float]  # nut centre on the table, relative to the peg
    artifact_prefix: str = ""


# Pegs sit at base x ~0.79 and y ~ +-0.10; the ROIs leave room for the robot / peg shift
# presets (up to 6 cm) without reaching the other peg.
SQUARE_SEATED = DisassemblySpec(
    name="square",
    peg_x_range=(0.62, 0.95),
    peg_y_range=(-0.05, 0.30),
    handle_center_offset=NUT_HANDLE_CENTER_OFFSET_M,
    grasp_offset=0.064,
    # Ring corners reach 6.2 cm, the handle tip 7.9 cm: the median of the 6.6-9 cm points
    # sits ~7.3 cm out, 0.9 cm beyond the grasp point.
    tip_radius_range=(0.066, 0.090),
    tip_to_grasp=0.009,
    place_offset_xy=(-0.17, 0.0),
)

NUT_ROI_RADIUS_M = 0.13  # peg axis -> farthest nut point (handle tip 7.9 cm + slack)
PEG_EXCLUSION_RADIUS_M = 0.019  # peg side faces seen at an angle; the ring starts at 2.3 cm
MAX_HOLE_TO_PEG_M = 0.012
MIN_TIP_POINTS = 15

HOVER_ABOVE_TABLE_M = 0.20
PREGRASP_ABOVE_GRASP_M = 0.08
# The peg top is 13 cm above the table; carry the nut with its bottom 4 cm above that.
CARRY_NUT_CENTER_ABOVE_TABLE_M = 0.18
LIFT_STEP_M = 0.025  # joint-space moves stay close to straight lines when short
PLACE_HOVER_ABOVE_M = 0.04
RELEASE_CLEARANCE_M = 0.005  # nut bottom above the table when the gripper opens
RETRACT_M = 0.12

record = make_recorder("nut_disassembly", TRACE, ARTIFACT_DIR)  # noqa: F405


def detect_seated_nut(
    points_base: np.ndarray, valid: np.ndarray, table_height: float, peg: dict[str, Any], spec: DisassemblySpec
) -> dict[str, Any]:
    """The nut ring lying on the table around ``peg``: centre, directed handle axis."""
    peg_xy = np.asarray(peg["center"], dtype=np.float64)[:2]
    z = points_base[:, :, 2]
    radial = np.linalg.norm(points_base[:, :, :2] - peg_xy, axis=2)
    raw_mask = (
        valid
        & (radial < NUT_ROI_RADIUS_M)
        & (radial > PEG_EXCLUSION_RADIUS_M)
        & (z > table_height + 0.004)
        & (z < table_height + 0.040)
    )
    mask = _clean_component(raw_mask)
    nut_points = points_base[mask]
    nut_points = nut_points[np.isfinite(nut_points).all(axis=1)]

    center_xy = peg_xy.copy()
    center_method = "peg_axis"
    try:
        hole_xy, _ = find_hole_center(mask, points_base)
        if float(np.linalg.norm(hole_xy - peg_xy)) < MAX_HOLE_TO_PEG_M:
            center_xy = hole_xy
            center_method = "hollow_center"
    except RuntimeError:
        pass

    # Only the outer end of the handle reaches past the ring's corners (6.2 cm from the
    # centre; the handle tip is at 7.9 cm): those points give the handle direction and a
    # grasp point on the handle itself, independent of the nut sitting a few mm off the peg
    # axis (the PCA axis was 10 deg off in that case and the fingers landed on the handle).
    radius = np.linalg.norm(nut_points[:, :2] - center_xy, axis=1)
    tip = nut_points[(radius > spec.tip_radius_range[0]) & (radius < spec.tip_radius_range[1])]
    if len(tip) >= MIN_TIP_POINTS:
        tip_xy = np.median(tip[:, :2], axis=0)
        axis = (tip_xy - center_xy) / np.linalg.norm(tip_xy - center_xy)
        grasp_xy = tip_xy - spec.tip_to_grasp * axis
        axis_method = "handle_tip"
    else:
        axis = estimate_handle_axis(nut_points[:, :2], center_xy)
        grasp_xy = center_xy + spec.grasp_offset * axis
        axis_method = f"pca:{len(tip)}_tip_points"
    center = np.array([center_xy[0], center_xy[1], table_height + 0.5 * NUT_THICKNESS_M])
    return {
        "mask": mask,
        "center": center,
        "handle_axis": axis,
        "grasp_xy": grasp_xy,
        "tip_points": int(len(tip)),
        "axis_method": axis_method,
        "center_method": center_method,
        "pixels": int(mask.sum()),
    }


def perceive_seated(spec: DisassemblySpec, table_height: float | None = None) -> dict[str, Any]:
    observation = get_observation()
    camera = observation[CAMERA_NAME]
    depth = _depth_2d(camera["images"]["depth"])
    _, points_base, valid = deproject_depth_image(depth, camera["intrinsics"], camera["pose_mat"])
    if table_height is None:
        table_height = estimate_table_height(points_base, valid)
    peg_roi = NutSpec(
        name=spec.name,
        source_x_range=(0.0, 0.0),
        source_y_range=(0.0, 0.0),
        peg_x_range=spec.peg_x_range,
        peg_y_range=spec.peg_y_range,
        handle_center_offset=spec.handle_center_offset,
        handle_x_range=(0.0, 0.0),
        handle_half_width=0.0,
        obb_center_offset=0.0,
    )
    peg = detect_square_peg(points_base, valid, table_height, peg_roi)
    nut = detect_seated_nut(points_base, valid, table_height, peg, spec)
    record(
        "perception",
        nut=spec.name,
        table_height=table_height,
        peg_top_center=peg["center"],
        nut_center=nut["center"],
        nut_center_method=nut["center_method"],
        handle_axis=nut["handle_axis"],
        axis_method=nut["axis_method"],
        tip_points=nut["tip_points"],
        grasp_xy=nut["grasp_xy"],
        nut_pixels=nut["pixels"],
    )
    return {"table_height": table_height, "peg": peg, "nut": nut}


class Mover:
    """Top-down moves on one IK twin: the grasp picks the twin clear of the joint limits and
    every later move keeps it (switching twins mid-carry spins the wrist half a turn)."""

    def __init__(self, rotation: np.ndarray) -> None:
        self.rotation = np.asarray(rotation, dtype=np.float64)
        self.quaternion = matrix_to_quaternion_wxyz(self.rotation)
        self.twin = 0

    def choose_twin(self, position: np.ndarray) -> None:
        _, self.twin, margin = solve_ik_symmetric(solve_ik, position, self.quaternion)
        record("ik_twin", twin=self.twin, margin=margin)

    def move(self, label: str, position: np.ndarray) -> None:
        position = np.asarray(position, dtype=np.float64)
        joints, twin, margin = solve_ik_symmetric(solve_ik, position, self.quaternion, preferred=self.twin)
        if twin != self.twin:
            # Keep the held nut's wrist branch unless the preferred one is unusable.
            record("ik_twin_switch", label=label, margin=margin)
            self.twin = twin
        record("motion", label=label, position=position, twin=twin, margin=margin)
        move_to_joints(joints)

    def move_straight(self, label: str, start: np.ndarray, end: np.ndarray, step: float = LIFT_STEP_M) -> None:
        start = np.asarray(start, dtype=np.float64)
        end = np.asarray(end, dtype=np.float64)
        count = max(1, int(math.ceil(float(np.linalg.norm(end - start)) / step)))
        for index in range(1, count + 1):
            self.move(f"{label}_{index}", start + (end - start) * index / count)


def disassemble(spec: DisassemblySpec, table_height: float | None = None) -> dict[str, Any]:
    """Perceive ``spec``'s seated nut, lift it off its peg and put it down on the table."""
    scene = perceive_seated(spec, table_height)
    table_z = float(scene["table_height"])
    nut = scene["nut"]
    peg_xy = np.asarray(scene["peg"]["center"], dtype=np.float64)[:2]
    axis = np.asarray(nut["handle_axis"], dtype=np.float64)

    grasp = analytic_handle_grasp({"handle_axis": axis, "handle_center": nut["center"]})
    grasp_xyz = nut["center"].copy()
    grasp_xyz[:2] = nut["grasp_xy"]
    grasp_to_center = nut["center"][:2] - grasp_xyz[:2]

    place_center = np.array([peg_xy[0] + spec.place_offset_xy[0], peg_xy[1] + spec.place_offset_xy[1]])
    place_xyz = np.array([*(place_center - grasp_to_center), table_z + 0.5 * NUT_THICKNESS_M + RELEASE_CLEARANCE_M])
    carry_z = table_z + CARRY_NUT_CENTER_ABOVE_TABLE_M
    record("plan", grasp=grasp_xyz, place=place_xyz, place_nut_center=place_center, carry_z=carry_z)

    if os.environ.get("CAPX_HEURISTIC_PERCEPTION_ONLY", "0") == "1":
        return {"mode": "S3_perception_only", "llm_calls": 0, "grasp": grasp_xyz, "place": place_xyz, "table_height": table_z}

    mover = Mover(grasp["rotation"])
    mover.choose_twin(grasp_xyz)
    open_gripper()
    hover = grasp_xyz.copy()
    hover[2] = table_z + HOVER_ABOVE_TABLE_M
    mover.move("hover_handle", hover)
    pregrasp = grasp_xyz + np.array([0.0, 0.0, PREGRASP_ABOVE_GRASP_M])
    mover.move("pregrasp_handle", pregrasp)
    mover.move_straight("descend", pregrasp, grasp_xyz, step=0.04)
    # move_to_joints returns once the joint error is under 0.02 rad, which near the table
    # leaves the fingers 1-2 cm short and high; re-opening the open gripper holds the target
    # for another 30 control steps so the arm settles onto the handle before closing.
    open_gripper()
    close_gripper()

    lifted = grasp_xyz.copy()
    lifted[2] = carry_z
    mover.move_straight("lift", grasp_xyz, lifted)
    above_place = place_xyz.copy()
    above_place[2] = carry_z
    mover.move_straight("carry", lifted, above_place, step=0.06)
    low = place_xyz + np.array([0.0, 0.0, PLACE_HOVER_ABOVE_M])
    mover.move_straight("lower", above_place, low, step=0.05)
    # Slow last approach: an overshooting 2 cm step touched the ring to the table and tipped
    # the nut ~7 deg in the fingers, which then fell 1 cm on release.
    mover.move_straight("place", low, place_xyz, step=0.01)
    close_gripper()  # already closed: settle at the release height (see the grasp above)
    open_gripper()
    mover.move_straight("retract", place_xyz, place_xyz + np.array([0.0, 0.0, RETRACT_M]), step=0.06)
    return {
        "mode": "S3",
        "llm_calls": 0,
        "nut": spec.name,
        "peg_top_center": scene["peg"]["center"],
        "nut_center_initial": nut["center"],
        "handle_axis": axis,
        "grasp": grasp_xyz,
        "place_nut_center": place_center,
        "table_height": table_z,
    }


def main() -> None:
    global RESULT

    np.random.seed(0)
    record("pipeline_start", mode="S3", llm_calls=0, nuts=[SQUARE_SEATED.name])
    RESULT = _jsonable(disassemble(SQUARE_SEATED))
    record("pipeline_complete", result=RESULT)


if __name__ == "__main__":
    main()
