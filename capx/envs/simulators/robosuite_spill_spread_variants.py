"""spill_spread: the reverse of spill_wipe. The table starts clean except for a marked
target region; the robot has to spread the brown stain over the whole region with the
sponge, then lift the sponge off the table.

Wiping has no physical reverse, so this inverts robosuite Wipe's marker mechanics instead:
spill_wipe hides a visible dirt marker when the sponge passes over it, spill_spread reveals
(deposits) a hidden one. Built on WipeVariants (robosuite_spill_wipe_variants.py), so every
spill_wipe preset carries over: the dirt material tint (colour presets tint the deposited
stain), lighting, robot offset, distractor, camera orbits, action noise / bias, paraphrases.
What differs:

  - Reset: the arena's `num_markers` dirt markers are moved from their random-walk path onto
    a regular grid inside one rectangular target region (two regions when the preset sets
    two_clusters: target_object_swap and harder_spill), all hidden. The region is drawn on
    the table as a thin, visual-only pale-yellow patch the camera sees. Its centre comes
    from the arena's own `sample_start_pos` (so object_position_shift's biased sampler moves
    it too), clipped so the whole region stays inside the original spill's coverage area.
  - Deposit: a marker becomes visible when its centre is under the pad footprint (robosuite
    Wipe's own `_get_active_markers` geometry) *while the pad is in contact with the table*.
    spill_wipe's rule only needs the pad within 2 cm above a marker; a deposit needs the
    sponge pressed on the table.
  - Success: at least `SUCCESS_FRACTION` of the region markers deposited, the sponge lifted
    off the table at the end (no pad-table contact and the pad underside at least
    `LIFT_MIN_M` above the table top), and none of the anti-cheat flags tracked over the
    episode: pad-table contact more than `OUTSIDE_TOL_M` outside every region (rubbing the
    whole table), a pad-table normal force above `FORCE_MAX_N` (ramming the sponge into the
    table), or any other robot geom touching the table (robosuite Wipe's own arm-collision
    termination rule).
  - Reward: 1.0 on success; otherwise 0.9 x the deposited fraction, halved once an
    anti-cheat flag is raised.
"""

from __future__ import annotations

from typing import Any, Sequence

import mujoco
import numpy as np
from robosuite.utils.mjcf_utils import array_to_string, find_elements, new_body, new_geom

from capx.envs.simulators.robosuite_spill_wipe_variants import (
    VARIATIONS as _WIPE_VARIATIONS,
    FrankaRobosuiteSpillWipeVariantsLowLevel,
    WipeVariants,
)

# Region half sizes (table frame: x away from the robot, y across), sampled per episode. The
# original spill (100 markers, a 4 cm wide random walk of 0.5 m) covers ~0.02 m^2 inside a
# bounding box of about 0.15-0.30 m; one region is 0.023-0.041 m^2.
REGION_HALF_X_RANGE_M = (0.065, 0.085)
REGION_HALF_Y_RANGE_M = (0.09, 0.12)
# Two regions (two_clusters presets) are each this much smaller and at least REGION_GAP_M apart.
TWO_REGION_SCALE = 0.75
REGION_GAP_M = 0.04
REGION_RGBA = (0.95, 0.85, 0.35, 1.0)
# The region stays inside the original spill's coverage area and inside the part of the table
# robot0_robotview sees whole (table frame, origin 0.46 m ahead of the robot base: the view
# narrows to |y| < 0.235 m at base x = 0.60 m), so the whole outline is visible at reset.
REGION_MAX_FAR_X_M = 0.13
REGION_MAX_ABS_Y_M = 0.20
REGION_THICKNESS_M = 0.0005  # half thickness of the visual patch on the table top

# Success / anti-cheat thresholds (measured, see docs/spill-spread.md).
SUCCESS_FRACTION = 0.9
LIFT_MIN_M = 0.01
OUTSIDE_TOL_M = 0.025
FORCE_MAX_N = 400.0

CANONICAL_PROMPT = "Spread the brown stain over the whole yellow marked region with the sponge."
PROMPT_PARAPHRASES = [
    CANONICAL_PROMPT,
    "Use the sponge to smear the brown stain across the entire yellow patch on the table.",
    "Cover all of the yellow marked area with the brown stain using the wiping tool.",
    "Rub the sponge over every part of the yellow region so it is stained brown everywhere.",
]

VARIATIONS: dict[str, dict[str, Any]] = dict(_WIPE_VARIATIONS)


def _grid_shape(count: int, aspect_xy: float) -> tuple[int, int]:
    """(nx, ny) with nx * ny == count (if any factor pair exists, the one closest to the
    region's x/y aspect), else the smallest near-aspect grid holding count cells."""
    best: tuple[float, int, int] | None = None
    for nx in range(1, count + 1):
        if count % nx:
            continue
        ny = count // nx
        score = abs(np.log((nx / ny) / aspect_xy))
        if best is None or score < best[0]:
            best = (score, nx, ny)
    assert best is not None
    if best[0] < np.log(3.0):
        return best[1], best[2]
    nx = max(1, int(round(np.sqrt(count * aspect_xy))))
    return nx, int(np.ceil(count / nx))


class SpreadVariants(WipeVariants):
    """WipeVariants with hidden markers on a marked region that the sponge deposits."""

    PRESETS = VARIATIONS
    CANONICAL_PROMPT = CANONICAL_PROMPT
    PROMPT_PARAPHRASES = PROMPT_PARAPHRASES
    MAX_REGIONS = 2

    def __init__(
        self,
        variation: str | Sequence[str] = "baseline",
        variation_overrides: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        # Region rectangles in the table body's frame: (cx, cy, hx, hy).
        self.regions: list[tuple[float, float, float, float]] = []
        self.region_marker_count = 0
        self._reset_spread_tracking()
        super().__init__(variation=variation, variation_overrides=variation_overrides, **kwargs)

    # ----------------------- Scene construction -----------------------

    def _load_model(self) -> None:
        super()._load_model()
        arena = self.model.mujoco_arena
        table_body = find_elements(root=arena.worldbody, tags="body", attribs={"name": "table"}, return_first=True)
        # Visual-only patches (no collision); positioned and sized per reset in _layout_regions.
        for k in range(self.MAX_REGIONS):
            body = new_body(name=f"spread_region{k}", pos=array_to_string([0.0, 0.0, arena.table_half_size[2]]))
            body.append(
                new_geom(
                    name=f"spread_region{k}_vis",
                    type="box",
                    size=[0.05, 0.05, REGION_THICKNESS_M],
                    pos=[0.0, 0.0, REGION_THICKNESS_M],
                    rgba=list(REGION_RGBA),
                    group=1,
                    contype=0,
                    conaffinity=0,
                )
            )
            table_body.append(body)

    def _setup_references(self) -> None:
        super()._setup_references()
        model = self.sim.model
        self._table_body_id = model.body_name2id("table")
        self._table_geom_id = model.geom_name2id("table_collision")
        self._region_body_ids = [model.body_name2id(f"spread_region{k}") for k in range(self.MAX_REGIONS)]
        self._region_geom_ids = [model.geom_name2id(f"spread_region{k}_vis") for k in range(self.MAX_REGIONS)]
        arm = self.robots[0].arms[0]
        gripper = self.robots[0].gripper[arm]
        pad_names = [name for name in gripper.contact_geoms if "wiping" in name]
        self._pad_geom_ids = {model.geom_name2id(name) for name in pad_names}
        self._corner_geom_ids = [model.geom_name2id(name) for name in gripper.important_geoms["corners"]]
        robot_geoms = [g for g in self.robots[0].robot_model.contact_geoms]
        self._arm_geom_ids = {model.geom_name2id(name) for name in robot_geoms} - self._pad_geom_ids

    # ----------------------- Reset -----------------------

    def _reset_spread_tracking(self) -> None:
        self.deposited: set[int] = set()
        self.max_outside_contact_m = 0.0
        self.outside_contact_steps = 0
        self.peak_pad_force_n = 0.0
        self.arm_table_contact = False
        self.pad_contact_steps = 0

    def _reset_internal(self) -> None:
        super()._reset_internal()
        self._layout_regions()
        self._reset_spread_tracking()

    def _sample_regions(self) -> list[tuple[float, float, float, float]]:
        arena = self.model.mujoco_arena
        max_x = arena.table_half_size[0] * arena.coverage_factor
        far_x = min(max_x, REGION_MAX_FAR_X_M)
        max_y = min(arena.table_half_size[1] * arena.coverage_factor, REGION_MAX_ABS_Y_M)
        n_regions = 2 if self.two_clusters else 1
        scale = TWO_REGION_SCALE if n_regions == 2 else 1.0
        regions: list[tuple[float, float, float, float]] = []
        for _ in range(n_regions):
            placed = None
            for _attempt in range(100):
                hx = min(scale * self.rng.uniform(*REGION_HALF_X_RANGE_M), (max_x + far_x) / 2)
                hy = min(scale * self.rng.uniform(*REGION_HALF_Y_RANGE_M), max_y)
                centre = np.asarray(arena.sample_start_pos(), dtype=np.float64)
                cx = float(np.clip(centre[0], -max_x + hx, far_x - hx))
                cy = float(np.clip(centre[1], -max_y + hy, max_y - hy))
                if all(
                    abs(cx - ox) >= hx + ohx + REGION_GAP_M or abs(cy - oy) >= hy + ohy + REGION_GAP_M
                    for ox, oy, ohx, ohy in regions
                ):
                    placed = (cx, cy, hx, hy)
                    break
            if placed is None:
                # Fall back to side by side across the table (always fits the coverage area).
                hy = min(scale * REGION_HALF_Y_RANGE_M[0], (max_y - REGION_GAP_M / 2) / 2)
                hx = scale * REGION_HALF_X_RANGE_M[0]
                cx = (far_x - max_x) / 2
                regions = [(cx, -hy - REGION_GAP_M / 2, hx, hy), (cx, hy + REGION_GAP_M / 2, hx, hy)][: n_regions]
                break
            regions.append(placed)
        return regions

    def _layout_regions(self, regions: list[tuple[float, float, float, float]] | None = None) -> None:
        """Place the region patch(es) and their hidden markers; `regions` (table frame
        (cx, cy, hx, hy) tuples) overrides the sampled layout, for tests."""
        arena = self.model.mujoco_arena
        model = self.sim.model
        self.regions = list(regions) if regions is not None else self._sample_regions()
        markers = arena.markers
        radius = arena.line_width / 2
        n_regions = len(self.regions)
        splits = np.array_split(np.arange(len(markers)), n_regions)
        top_z = arena.table_half_size[2]
        for k in range(self.MAX_REGIONS):
            geom_id = self._region_geom_ids[k]
            if k < n_regions:
                cx, cy, hx, hy = self.regions[k]
                model.body_pos[self._region_body_ids[k]] = [cx, cy, top_z]
                model.geom_size[geom_id] = [hx, hy, REGION_THICKNESS_M]
                model.geom_rgba[geom_id] = REGION_RGBA
            else:
                model.body_pos[self._region_body_ids[k]] = [0.0, 0.0, top_z]
                model.geom_rgba[geom_id][3] = 0.0
        for k, indices in enumerate(splits):
            cx, cy, hx, hy = self.regions[k]
            # Marker discs (4 cm) stay inside the outline: centres inset by the disc radius.
            ix, iy = max(hx - radius, 0.0), max(hy - radius, 0.0)
            nx, ny = _grid_shape(len(indices), (ix + 1e-6) / (iy + 1e-6))
            xs = np.linspace(cx - ix, cx + ix, nx) if nx > 1 else np.array([cx])
            ys = np.linspace(cy - iy, cy + iy, ny) if ny > 1 else np.array([cy])
            cells = [(x, y) for x in xs for y in ys]
            for marker_index, (x, y) in zip(indices, cells):
                marker = markers[marker_index]
                model.body_pos[model.body_name2id(marker.root_body)] = [x, y, top_z]
                model.geom_rgba[model.geom_name2id(marker.visual_geoms[0])][3] = 0.0
        self.region_marker_count = len(markers)
        self.sim.forward()

    def _get_wipe_information(self):
        """Wipe's wipe_radius / wipe_centroid / gripper_to_wipe_centroid observations are the
        centroid of the not-yet-wiped markers: here that is the hidden region's ground-truth
        centre, which the policy must find by looking. Report nothing instead."""
        return 0.0, np.zeros(3), np.zeros(3)

    # ----------------------- Per-step tracking -----------------------

    def _table_top_world(self) -> np.ndarray:
        arena = self.model.mujoco_arena
        return np.asarray(self.sim.data.body_xpos[self._table_body_id]) + np.array([0.0, 0.0, arena.table_half_size[2]])

    def outside_distance(self, world_xy: np.ndarray) -> float:
        """Distance (m) of a world-frame xy point outside the nearest region; 0 inside."""
        local = np.asarray(world_xy, dtype=np.float64)[:2] - np.asarray(self.sim.data.body_xpos[self._table_body_id])[:2]
        best = np.inf
        for cx, cy, hx, hy in self.regions:
            dx = max(abs(local[0] - cx) - hx, 0.0)
            dy = max(abs(local[1] - cy) - hy, 0.0)
            best = min(best, float(np.hypot(dx, dy)))
        return best

    def _pad_table_contacts(self) -> tuple[list[np.ndarray], float]:
        """World positions of pad-table contacts and their summed normal force (N); also
        flags any other robot geom touching the table."""
        data = self.sim.data
        points: list[np.ndarray] = []
        force_n = 0.0
        wrench = np.zeros(6)
        for i in range(data.ncon):
            contact = data.contact[i]
            g1, g2 = int(contact.geom1), int(contact.geom2)
            if self._table_geom_id not in (g1, g2):
                continue
            other = g2 if g1 == self._table_geom_id else g1
            if other in self._pad_geom_ids:
                points.append(np.array(contact.pos))
                mujoco.mj_contactForce(self.sim.model._model, data._data, i, wrench)
                force_n += abs(float(wrench[0]))
            elif other in self._arm_geom_ids:
                self.arm_table_contact = True
        return points, force_n

    def _update_spread(self) -> None:
        points, force_n = self._pad_table_contacts()
        if not points:
            return
        self.pad_contact_steps += 1
        self.peak_pad_force_n = max(self.peak_pad_force_n, force_n)
        outside = max(self.outside_distance(p) for p in points)
        self.max_outside_contact_m = max(self.max_outside_contact_m, outside)
        if outside > OUTSIDE_TOL_M:
            self.outside_contact_steps += 1
        markers = self.model.mujoco_arena.markers
        index_of = {marker.name: i for i, marker in enumerate(markers)}
        arm = self.robots[0].arms[0]
        for marker in self._get_active_markers(self.robots[0].gripper[arm].important_geoms["corners"]):
            i = index_of[marker.name]
            if i not in self.deposited:
                self.deposited.add(i)
                self.sim.model.geom_rgba[self.sim.model.geom_name2id(marker.visual_geoms[0])][3] = 1.0

    # ----------------------- Success / reward -----------------------

    def pad_lifted(self) -> bool:
        points, _ = self._pad_table_contacts()
        corner_z = min(float(self.sim.data.geom_xpos[g][2]) for g in self._corner_geom_ids)
        return not points and corner_z - float(self._table_top_world()[2]) >= LIFT_MIN_M

    def spread_status(self) -> dict[str, Any]:
        total = max(1, self.region_marker_count)
        return {
            "deposited_fraction": len(self.deposited) / total,
            "deposited": len(self.deposited),
            "markers": self.region_marker_count,
            "pad_lifted": self.pad_lifted(),
            "max_outside_contact_m": self.max_outside_contact_m,
            "outside_contact_steps": self.outside_contact_steps,
            "peak_pad_force_n": self.peak_pad_force_n,
            "arm_table_contact": self.arm_table_contact,
            "pad_contact_steps": self.pad_contact_steps,
            "regions": [tuple(round(v, 4) for v in r) for r in self.regions],
        }

    def cheat_flags(self) -> list[str]:
        flags = []
        if self.max_outside_contact_m > OUTSIDE_TOL_M:
            flags.append("pressed_outside_region")
        if self.peak_pad_force_n > FORCE_MAX_N:
            flags.append("excess_force")
        if self.arm_table_contact:
            flags.append("arm_table_contact")
        return flags

    def _check_success(self) -> bool:
        fraction = len(self.deposited) / max(1, self.region_marker_count)
        return fraction >= SUCCESS_FRACTION and not self.cheat_flags() and self.pad_lifted()

    def reward(self, action=None) -> float:
        self._update_spread()
        if self._check_success():
            return 1.0
        fraction = len(self.deposited) / max(1, self.region_marker_count)
        return 0.9 * fraction * (0.5 if self.cheat_flags() else 1.0)


class FrankaRobosuiteSpillSpreadVariantsLowLevel(FrankaRobosuiteSpillWipeVariantsLowLevel):
    """Same control/observation interface as the spill_wipe variants wrapper, backed by
    SpreadVariants. compute_reward / task_completed come from SpreadVariants.reward /
    _check_success."""

    VARIANTS_ENV_CLS = SpreadVariants


__all__ = ["SpreadVariants", "FrankaRobosuiteSpillSpreadVariantsLowLevel", "VARIATIONS"]
