"""nut_disassembly: the reverse of nut_assembly. The nut starts seated on its peg (the
original task's success state) and has to be lifted off and put down flat on the table.

Built on NutAssemblyVariants (robosuite_nut_assembly_variants.py), so every nut_assembly
preset (colour, lighting, robot position, distractor nut, round-nut swap, paraphrase,
compound_hard, camera orbits, action_noise_* / action_bias_*) carries over. What differs:

  - Reset: after the usual placement, each scored nut is teleported onto its peg (centred,
    resting on the table, handle pointing roughly towards the robot, see
    SQUARE_HANDLE_YAWS_DEG); the wrapper's 100 settle steps let it come to rest.
    `object_position_shift` moves the peg (with the nut on it) instead of the nut's drop
    zone, by the same biased offset.
  - moving_all_slow / moving_all_fast (variant_dynamic.py, cfg `move_all`): both pegs slide
    back and forth (each on its own straight 20 cm path, x/y slide joints driven every
    substep, peg-table contact excluded) and push the seated nut along; a distractor nut on
    the table rides its own hidden carrier. There is no target carrier: the seated nut
    moves only because its peg does. The paths are drawn after the nut is seated (on the
    shifted peg), within reach of the robot (NutAssemblyVariants._peg_reach_walls).
  - Success, for every scored nut (both nuts under `both_nuts`): off its peg (no contact,
    centre at least `MIN_PEG_DISTANCE_M` from the peg axis; under moving_all_* at least
    `MIN_PEG_PATH_DISTANCE_M` from every point of EITHER peg's path, so no peg can sweep
    into it later, and touching neither peg), resting on the table (in contact
    with it, centre within `RESTING_SLACK_M` of a flat nut's height), flat (tilt at most
    `MAX_TILT_DEG`), not grasped, touching no robot geom and not the other nut, gripper at
    least `MIN_GRIPPER_DISTANCE_M` away, never dropped from more than `MAX_DROP_M` and never
    sliding faster than `MAX_FREE_SPEED_MPS` while free of the robot (both tracked at every
    physics step). A distractor nut must stay within `DISTRACTOR_MAX_DRIFT_M` of where it
    settled (under moving_all_*: of where its carrier has taken it).
  - Reward: 1.0 on success; otherwise 0.5 x the mean over scored nuts of three stages
    (off the peg; plus resting flat on the table; plus released and the gripper away) / 3.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from capx.envs.simulators.robosuite_nut_assembly_variants import (
    _NUT_SAMPLER_DEFAULT_RANGES,
    VARIATIONS as _ASSEMBLY_VARIATIONS,
    FrankaRobosuiteNutAssemblyVariantsLowLevel,
    NutAssemblyVariants,
)
from capx.envs.simulators.robosuite_nut_assembly_variants import PEG_BODY_NAMES
from capx.envs.simulators.variant_dynamic import MOVING_TARGET_KEY, _segment_point_distance, is_moving_target_preset

NUT_HALF_THICKNESS_M = 0.01
# Centre of a flat nut resting on the table is table + 0.010; 5 mm slack for contact
# penetration and a nut resting on its handle edge.
RESTING_SLACK_M = 0.005
MAX_TILT_DEG = 10.0
# Peg axis to nut centre. The square ring's outer half-side is 4.4 cm (corner 6.2 cm), the
# peg's half-side 1.6 cm: 10 cm leaves a visible gap whichever way the nut lies.
MIN_PEG_DISTANCE_M = 0.10
# moving_all_*: nut centre to the nearest point of each peg's swept path. The nut reaches
# 7.9 cm from its centre (handle tip) and the peg 2.3 cm, so 12 cm keeps a sweeping peg
# clear of a nut lying there at any yaw.
MIN_PEG_PATH_DISTANCE_M = 0.12
# Footprint of a peg carrying a seated nut, for keeping the two pegs' paths apart: the ring's
# corner reaches 6.2 cm from the axis, and the handle (pointing towards the robot, within
# 20 deg for the square nut, 45 deg for the round one) at most 5.6 cm sideways.
SEATED_NUT_FOOTPRINT_RADIUS_M = 0.065
# Gripper site to nut centre. nut_assembly's own success needs r_reach < 0.6, i.e. > 6.9 cm;
# 8 cm puts the open fingers clearly off the handle (5.4 cm from the centre).
MIN_GRIPPER_DISTANCE_M = 0.08
# Largest height lost while touching nothing (released / dropped / thrown); a careful
# release from a couple of mm above the table loses ~3 mm, see docs/nut-disassembly.md.
MAX_DROP_M = 0.02
# Peak horizontal nut speed while it touches no robot geom (a push, fling or throw; falls are
# MAX_DROP_M's job). A nut released from a few mm slides at < 0.05 m/s.
MAX_FREE_SPEED_MPS = 0.3
DISTRACTOR_MAX_DRIFT_M = 0.03
BOTH_NUTS_MAX_STEPS = 2000

# Seated yaw (handle direction, world frame): the handle points towards the robot (-x), within
# 20 deg for the square nut (whose ring fits the square peg at any yaw only with 0.15 mm to
# spare at 45 deg) and 45 deg for the round one. The pegs stand 0.79-0.80 m from the robot
# base, and a top-down grasp at table height is only reachable out to ~0.77 m (PyRoki IK
# misses by 1 cm at 0.79 m and 3 cm at 0.82 m), so a handle pointing sideways or away cannot
# be grasped from above at all.
SQUARE_HANDLE_YAWS_DEG = (180.0,)
SQUARE_YAW_JITTER_DEG = 20.0
ROUND_HANDLE_YAW_RANGE_DEG = (135.0, 225.0)

CANONICAL_PROMPT_TEMPLATE = (
    "Take the {nut} nut off the {nut} peg and put it down flat on the table. Quaternions are WXYZ."
)
PROMPT_PARAPHRASE_TEMPLATES = [
    CANONICAL_PROMPT_TEMPLATE,
    "Remove the {nut} nut from its {nut} peg and lay it on the table. Quaternions are WXYZ.",
    "Lift the {nut} nut up off the {nut} peg and set it down on the table. Quaternions are WXYZ.",
    "Disassemble the {nut} nut from the {nut}-shaped peg and leave it on the table. Quaternions are WXYZ.",
]

# Same preset table as nut_assembly; `both_nuts` (both nuts start on their pegs, both must
# come off) is this task's difficulty preset too. The moving_target_* presets are dropped
# (the nut starts seated on its peg: a carrier under it alone would drag it against the
# peg); the moving_all_* presets stay: the pegs move and push the seated nut along. The
# random-walk moving_all_random* presets are dropped too: this task's nut placement keeps clear
# of each peg's straight swept path, which a random walk does not have.
VARIATIONS: dict[str, dict[str, Any]] = {
    name: cfg
    for name, cfg in _ASSEMBLY_VARIATIONS.items()
    if not is_moving_target_preset(name)
    or (cfg[MOVING_TARGET_KEY].get("move_all") and cfg[MOVING_TARGET_KEY].get("trajectory", "linear") == "linear")
}


class NutDisassemblyVariants(NutAssemblyVariants):
    """NutAssemblyVariants starting from the assembled state, scored on taking the nut off."""

    PRESETS = VARIATIONS

    def __init__(
        self,
        variation: str | Sequence[str] = "baseline",
        variation_overrides: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self._tracking = False
        self._track: dict[str, dict[str, Any]] = {}
        self._distractor_start: dict[str, np.ndarray] = {}
        self._seating = False
        super().__init__(variation=variation, variation_overrides=variation_overrides, **kwargs)

    # ----------------------- Scene / reset -----------------------

    def _apply_object_position_bias(self) -> None:
        """object_position_bias moves the peg at reset (_shift_peg) instead of the nut's
        drop zone: the nut no longer starts in that zone."""

    @property
    def scored_nuts(self) -> list[Any]:
        if self.variation_config.get("both_nuts", False):
            return list(self.nuts)
        return [self.nuts[self.nut_id]]

    def _peg_body_id(self, nut: Any) -> int:
        return self.peg1_body_id if nut.name == "SquareNut" else self.peg2_body_id

    # ----------------------- moving_all_* (variant_dynamic.py) -----------------------

    def _moving_target_object(self) -> Any:
        # No target carrier: the seated nut moves with its peg.
        return None

    def _moving_secondary_objects(self) -> list[Any]:
        # Only a distractor nut lies free on the table; a scored nut sits on its peg.
        scored = {nut.name for nut in self.scored_nuts}
        return [obj for obj in super()._moving_secondary_objects() if obj.name not in scored]

    def _moving_object_radius(self, obj: Any) -> float:
        # A peg carrying a scored nut sweeps the nut's footprint along.
        if isinstance(obj, str):
            scored_pegs = {PEG_BODY_NAMES[0] if nut.name == "SquareNut" else PEG_BODY_NAMES[1] for nut in self.scored_nuts}
            if obj in scored_pegs:
                return SEATED_NUT_FOOTPRINT_RADIUS_M
        return super()._moving_object_radius(obj)

    def _reset_moving_carriers(self) -> None:
        # Deferred while NutAssemblyVariants' reset runs: the paths start from where the pegs
        # are after _shift_peg, see _reset_internal.
        if not self._seating:
            super()._reset_moving_carriers()

    def peg_paths(self) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """Peg body id -> world-xy end points of its swept path (moving_all_* only)."""
        paths = {}
        for carrier, ref, kind in getattr(self, "_moving_secondaries", []):
            if kind == "body" and carrier.segment is not None:
                paths[self.sim.model.body_name2id(ref)] = carrier.segment
        return paths

    def _carrier_of(self, nut: Any) -> Any:
        for carrier, ref, kind in getattr(self, "_moving_secondaries", []):
            if kind == "object" and ref.name == nut.name:
                return carrier
        return None

    def _setup_references(self) -> None:
        super()._setup_references()
        model = self.sim.model
        self._peg_default_pos = {
            bid: np.array(model.body_pos[bid], dtype=np.float64) for bid in (self.peg1_body_id, self.peg2_body_id)
        }
        self._robot_body_ids = {
            bid for bid in range(model.nbody) if (model.body_id2name(bid) or "").startswith(("robot0_", "gripper0_"))
        }
        self._nut_geom_sets = {nut.name: set(self.obj_geom_id[nut.name]) for nut in self.nuts}
        self._nut_qvel_addr = {nut.name: model.get_joint_qvel_addr(nut.joints[0])[0] for nut in self.nuts}

    def _shift_peg(self) -> None:
        model = self.sim.model
        for bid, pos in self._peg_default_pos.items():
            model.body_pos[bid] = pos
        pos_cfg = self.variation_config.get("object_position_bias")
        if pos_cfg is None or self.variation_config.get("both_nuts", False):
            return
        # The offset nut_assembly's biased sampler would apply to the nut, relative to the
        # centre of its default drop zone, applied to the peg instead.
        ranges = _NUT_SAMPLER_DEFAULT_RANGES[self._active_nut_name]
        bias = pos_cfg.get("bias", (0.0, 0.0))
        scale = pos_cfg.get("scale", 1.0)
        offset = np.zeros(3)
        for axis, key in enumerate(("x_range", "y_range")):
            lo, hi = ranges[key]
            center, half = (lo + hi) / 2.0, (hi - lo) / 2.0
            new_lo = float(np.clip(center + bias[axis] * half - half * scale, lo, hi))
            new_hi = float(np.clip(center + bias[axis] * half + half * scale, lo, hi))
            offset[axis] = self.rng.uniform(new_lo, new_hi) - center
        bid = self._peg_body_id(self.nuts[self.nut_id])
        model.body_pos[bid] = self._peg_default_pos[bid] + offset

    def _seated_yaw(self, nut: Any) -> float:
        if nut.name == "SquareNut":
            base = float(self.rng.choice(SQUARE_HANDLE_YAWS_DEG))
            yaw = base + self.rng.uniform(-SQUARE_YAW_JITTER_DEG, SQUARE_YAW_JITTER_DEG)
        else:
            yaw = self.rng.uniform(*ROUND_HANDLE_YAW_RANGE_DEG)
        return math.radians(yaw)

    def _reset_internal(self) -> None:
        self._seating = True
        try:
            super()._reset_internal()
        finally:
            self._seating = False
        # Moving pegs start at their MJCF (or shifted) spot: zero their slide joints.
        for carrier in self.moving_secondaries:
            if carrier._qpos_addr is not None:
                for addr in carrier._qpos_addr:
                    self.sim.data.qpos[addr] = 0.0
        self._shift_peg()
        self.sim.forward()
        table_z = float(self.table_offset[2])
        for nut in self.scored_nuts:
            peg_xy = np.array(self.sim.data.body_xpos[self._peg_body_id(nut)][:2])
            yaw = self._seated_yaw(nut)
            qpos = np.array(
                [peg_xy[0], peg_xy[1], table_z + NUT_HALF_THICKNESS_M + 0.0005, math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
            )
            self.sim.data.set_joint_qpos(nut.joints[0], qpos)
            addr = self._nut_qvel_addr[nut.name]
            self.sim.data.qvel[addr : addr + 6] = 0.0
        self.sim.forward()
        self._reset_moving_carriers()
        # The wrapper starts tracking once its settle steps are done.
        self._tracking = False
        self._track = {}
        self._distractor_start = {}

    def _sample_language(self) -> str:
        paraphrase = self.variation_config.get("paraphrase_language", False)
        template = str(self.rng.choice(PROMPT_PARAPHRASE_TEMPLATES)) if paraphrase else CANONICAL_PROMPT_TEMPLATE
        return template.format(nut=self.active_nut_type)

    # ----------------------- Episode tracking -----------------------

    def start_tracking(self) -> None:
        """Called by the wrapper once the seated nut has settled; from here on every physics
        step updates each scored nut's drop / free-speed record."""
        self._track = {
            nut.name: {"air_max_z": None, "max_drop_m": 0.0, "max_free_speed_mps": 0.0} for nut in self.scored_nuts
        }
        scored = {nut.name for nut in self.scored_nuts}
        self._distractor_start = {}
        if self.variation_config.get("distractor_classes"):
            for nut in self.nuts:
                if nut.name not in scored:
                    self._distractor_start[nut.name] = self._nut_pos(nut)[:2] - self._carrier_offset(nut)
        self._tracking = True

    def _pre_action(self, action, policy_step=False):
        super()._pre_action(action, policy_step)
        if self._tracking:
            self._track_step()

    def _track_step(self) -> None:
        for nut in self.scored_nuts:
            record = self._track.get(nut.name)
            if record is None:
                continue
            bodies = self._contact_bodies(nut)
            z = float(self.sim.data.body_xpos[self.obj_body_id[nut.name]][2])
            if not bodies:
                record["air_max_z"] = z if record["air_max_z"] is None else max(record["air_max_z"], z)
            elif record["air_max_z"] is not None:
                record["max_drop_m"] = max(record["max_drop_m"], record["air_max_z"] - z)
                record["air_max_z"] = None
            if not bodies & self._robot_body_ids:
                addr = self._nut_qvel_addr[nut.name]
                speed = float(np.linalg.norm(self.sim.data.qvel[addr : addr + 2]))
                record["max_free_speed_mps"] = max(record["max_free_speed_mps"], speed)

    # ----------------------- Success / reward -----------------------

    def _carrier_offset(self, nut: Any) -> np.ndarray:
        """Current displacement of the carrier under `nut` (zero without one)."""
        carrier = self._carrier_of(nut)
        if carrier is None:
            return np.zeros(2)
        return carrier.displacement(carrier.elapsed(self.sim))[0]

    def _nut_pos(self, nut: Any) -> np.ndarray:
        return np.array(self.sim.data.body_xpos[self.obj_body_id[nut.name]], dtype=np.float64)

    def _contact_bodies(self, nut: Any) -> set[int]:
        """Bodies (other than the nut itself) any of the nut's geoms touch."""
        geoms = self._nut_geom_sets[nut.name]
        geom_body = self.sim.model.geom_bodyid
        data = self.sim.data
        bodies: set[int] = set()
        for i in range(data.ncon):
            contact = data.contact[i]
            g1, g2 = int(contact.geom1), int(contact.geom2)
            if g1 in geoms and g2 not in geoms:
                bodies.add(int(geom_body[g2]))
            elif g2 in geoms and g1 not in geoms:
                bodies.add(int(geom_body[g1]))
        return bodies

    def nut_status(self, nut: Any) -> dict[str, Any]:
        """Every term of the success check for one nut, for logging and tests."""
        pos = self._nut_pos(nut)
        peg_bid = self._peg_body_id(nut)
        peg_xy = np.array(self.sim.data.body_xpos[peg_bid][:2])
        bodies = self._contact_bodies(nut)
        xmat = np.array(self.sim.data.body_xmat[self.obj_body_id[nut.name]]).reshape(3, 3)
        tilt = math.degrees(math.acos(float(np.clip(xmat[2, 2], -1.0, 1.0))))
        eef = np.array(self.sim.data.site_xpos[self.robots[0].eef_site_id["right"]])
        record = self._track.get(nut.name, {})
        height = float(pos[2]) - float(self.table_offset[2])
        paths = self.peg_paths()
        if paths:
            # Moving pegs: distance to the nearest point any peg will sweep through.
            peg_distance = min(_segment_point_distance(a, b, pos[:2]) for a, b in paths.values())
            required = MIN_PEG_PATH_DISTANCE_M
        else:
            peg_distance = float(np.linalg.norm(pos[:2] - peg_xy))
            required = MIN_PEG_DISTANCE_M
        return {
            "peg_distance_m": float(peg_distance),
            "peg_distance_required_m": required,
            "touching_peg": bool({self.peg1_body_id, self.peg2_body_id} & bodies),
            "touching_table": self.table_body_id in bodies,
            "height_m": height,
            "tilt_deg": tilt,
            "grasped": bool(self._check_grasp(gripper=self.robots[0].gripper, object_geoms=nut)),
            "touching_robot": bool(bodies & self._robot_body_ids),
            "touching_other_nut": any(self.obj_body_id[other.name] in bodies for other in self.nuts if other is not nut),
            "gripper_distance_m": float(np.linalg.norm(eef - pos)),
            "max_drop_m": float(record.get("max_drop_m", 0.0)),
            "max_free_speed_mps": float(record.get("max_free_speed_mps", 0.0)),
        }

    @staticmethod
    def _stages(s: dict[str, Any]) -> tuple[bool, bool, bool]:
        off_peg = s["peg_distance_m"] >= s.get("peg_distance_required_m", MIN_PEG_DISTANCE_M) and not s["touching_peg"]
        on_table = (
            off_peg
            and s["touching_table"]
            and s["height_m"] <= NUT_HALF_THICKNESS_M + RESTING_SLACK_M
            and s["tilt_deg"] <= MAX_TILT_DEG
        )
        released = (
            on_table
            and not s["grasped"]
            and not s["touching_robot"]
            and not s["touching_other_nut"]
            and s["gripper_distance_m"] >= MIN_GRIPPER_DISTANCE_M
        )
        return off_peg, on_table, released

    def disassembly_status(self) -> dict[str, Any]:
        nuts = {nut.name: self.nut_status(nut) for nut in self.scored_nuts}
        drift = {
            nut.name: float(np.linalg.norm(self._nut_pos(nut)[:2] - self._carrier_offset(nut) - self._distractor_start[nut.name]))
            for nut in self.nuts
            if nut.name in self._distractor_start
        }
        return {"nuts": nuts, "distractor_drift_m": drift}

    def _check_success(self) -> bool:
        status = self.disassembly_status()
        for s in status["nuts"].values():
            if not all(self._stages(s)):
                return False
            if s["max_drop_m"] > MAX_DROP_M or s["max_free_speed_mps"] > MAX_FREE_SPEED_MPS:
                return False
        return all(d <= DISTRACTOR_MAX_DRIFT_M for d in status["distractor_drift_m"].values())

    def reward(self, action=None) -> float:
        if self._check_success():
            return 1.0
        nuts = self.disassembly_status()["nuts"].values()
        stages = [sum(self._stages(s)) / 3.0 for s in nuts]
        return 0.5 * float(np.mean(stages)) if stages else 0.0


class FrankaRobosuiteNutDisassemblyVariantsLowLevel(FrankaRobosuiteNutAssemblyVariantsLowLevel):
    """Same control/observation interface as the nut_assembly variants wrapper; the episode
    tracking (drop height, free speed) starts once reset's settle steps are done."""

    VARIANTS_ENV_CLS = NutDisassemblyVariants

    def __init__(self, *args: Any, max_steps: int = 1000, **kwargs: Any) -> None:
        variation = kwargs.get("variation", "baseline")
        names = [variation] if isinstance(variation, str) else list(variation)
        if "both_nuts" in names:
            # Two lift-carry-place cycles; one takes ~500 of the 1000-step horizon.
            max_steps = max(max_steps, BOTH_NUTS_MAX_STEPS)
        super().__init__(*args, max_steps=max_steps, **kwargs)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        obs, info = super().reset(seed=seed, options=options)
        self.robosuite_env.start_tracking()
        return obs, info

    def compute_reward(self) -> float:
        return float(self.robosuite_env.reward(action=None))

    def task_completed(self) -> bool:
        return bool(self.robosuite_env._check_success())


__all__ = [
    "NutDisassemblyVariants",
    "FrankaRobosuiteNutDisassemblyVariantsLowLevel",
    "VARIATIONS",
]
