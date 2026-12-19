"""Moving-target perturbation: a task object slides across the table during the episode.

Mechanism, after LIBERO-Dynamic (arXiv 2610.24579): a hidden carrier slab under the target,
not a teleport. The slab is a body with x/y slide joints whose position AND velocity are
written before every physics substep, so MuJoCo's contact friction carries the object the
same way a conveyor would. The object stays force-driven: it can be grasped, lifted off the
slab, knocked over or pushed, and the slab keeps moving underneath whatever happens.

  - The slab is a group-0 collision geom: robosuite never renders group 0 (its
    `render_collision_mesh=False` default), so it is invisible in RGB and depth alike.
  - Contact bits: the slab has contype = conaffinity = CARRIER_CONTACT_BIT (2); the target's
    collision geoms get that bit added to their conaffinity (1 -> 3). So the slab touches the
    target and nothing else (table, grippers, other objects all stay at 1/1), and the target
    still touches everything it did before. Anything resting ON the target (a stacked cube)
    rides along through its own friction with the target.
  - The slab's top is CARRIER_CLEARANCE_M above the table, so the target rests on the slab,
    2 mm higher than before; task success checks measured from the table top are unaffected.
  - A mocap body would NOT work here: mocap bodies have zero velocity in the constraint
    solver, so friction would pin the object to the world instead of dragging it.

Trajectory (`trajectory: "linear"`): straight-line ping-pong along a direction in the table
plane, constant speed, triangle wave of amplitude `amplitude_m` (default 0.10 m, a 20 cm
span) through the object's sampled start spot. Direction and start phase are drawn from the
robosuite env's rng at every reset (a seeded trial is reproducible); the displacement is zero
at the first driven step so the object starts exactly where the placement sampler put it.
The sweep avoids the obstacles the env reports (other objects, pegs: see
`MovingTargetMixin._moving_target_obstacles`) and stays on the table. The slab is driven from
the sim clock (`sim.data.time`), so motion only happens while the simulation steps:
perception calls and LLM turns, which do not step the simulation, do not move the object. A
latency model (charging perception calls sim steps) is deliberately not part of this preset.

Presets layer onto any task preset ("moving_target_slow+lighting_dim"). Speeds follow
LIBERO-Dynamic's two lower tiers; its 0.09 m/s tier is left out for now.

Wiring a task env (see robosuite_cube_lift_variants.py for the reference):

    class LiftVariants(MovingTargetMixin, VariantMixin, Lift):
        MOVING_TARGET_ATTR = "cube"          # the robosuite MujocoObject that moves
        def _load_model(self):
            ...                               # build the scene as before
            self._install_moving_target()     # last, with the final target object
        def _moving_target_obstacles(self):   # optional: [(world_xy, radius_m), ...]
            return [(self.sim.data.body_xpos[self.cubeB_body_id][:2], 0.04)]

`VARIATIONS.update(MOVING_TARGET_PRESETS)` adds the presets; envs whose start state cannot
move (object already in the hand, nut seated on its peg) filter them out with
`is_moving_target_preset`.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from robosuite.utils.mjcf_utils import find_elements, new_body, new_geom, new_joint

MOVING_TARGET_KEY = "moving_target"

MOVING_TARGET_PRESETS: dict[str, dict[str, Any]] = {
    "moving_target_slow": {MOVING_TARGET_KEY: {"speed_mps": 0.03}},
    "moving_target_fast": {MOVING_TARGET_KEY: {"speed_mps": 0.06}},
}

MOVING_TARGET_DEFAULTS: dict[str, Any] = {
    "speed_mps": 0.03,
    "amplitude_m": 0.10,
    "trajectory": "linear",
    # Half extents of the slab (x, y). 0.30 m covers a +-10 cm path anywhere in every task's
    # sampling region with margin on a 0.8 m table.
    "carrier_half_size_m": 0.30,
    # Sliding friction between slab and object; the Lift cube's own geom friction is 1.0.
    "friction": 1.0,
    # Keep the swept segment this far inside the table edge, and this far from obstacles
    # (added to the obstacle's own radius).
    "table_margin_m": 0.08,
    "obstacle_margin_m": 0.02,
}

CARRIER_CONTACT_BIT = 2
CARRIER_CLEARANCE_M = 0.002  # slab top above the table top
CARRIER_HALF_THICKNESS_M = 0.001
TABLE_HALF_SIZE_M = 0.40  # robosuite TableArena default (0.8 m square); the mixin passes the env's own table


def moving_target_config(variation_config: dict[str, Any]) -> dict[str, Any] | None:
    """The resolved `moving_target` block (defaults filled in), or None without the preset."""
    cfg = variation_config.get(MOVING_TARGET_KEY)
    if not cfg:
        return None
    return {**MOVING_TARGET_DEFAULTS, **cfg}


def is_moving_target_preset(name: str) -> bool:
    return name in MOVING_TARGET_PRESETS


def moving_target_sentence(subject: str, cm_per_s: int, *, extra: str = "") -> str:
    """The prompt text every task appends to its Goal line under a moving_target preset.
    `subject` names the moving object ("The hammer"); `extra` is appended verbatim."""
    text = (
        f" {subject} is moving: it slides across the table in a straight line, back and forth"
        f" over a span of about 20 cm, at roughly {cm_per_s} cm per second, and it keeps moving"
        " while the robot acts. Robot motions (any goto / move call, opening or closing a"
        " gripper) take simulated time (up to a few seconds each) during which it keeps moving;"
        " perception calls (sample_grasp_pose, get_object_pose, get_observation) take no"
        " simulated time, so two perceptions with no motion in between see the same position."
        " Observe it at two different times (for example before and after a robot motion) to"
        " estimate its direction and speed, perceive it again right before grasping, and aim"
        " the grasp at where it will be when the gripper arrives, not at where it was seen."
    )
    return text + (" " + extra if extra else "")


def _triangle(u: float, amplitude: float) -> tuple[float, float]:
    """Triangle wave of amplitude A and period 4A in the path parameter u (metres travelled):
    returns (position in [-A, A], direction sign of the motion)."""
    period = 4.0 * amplitude
    phase = (u + amplitude) % period
    if phase < 2.0 * amplitude:
        return phase - amplitude, 1.0
    return 3.0 * amplitude - phase, -1.0


def _segment_point_distance(a: np.ndarray, b: np.ndarray, p: np.ndarray) -> float:
    ab = b - a
    denom = float(np.dot(ab, ab))
    t = 0.0 if denom == 0.0 else float(np.clip(np.dot(p - a, ab) / denom, 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


class MovingTargetCarrier:
    """The hidden slab under one target object and its trajectory. One per moving object.

    Lifecycle, mirroring robosuite's: `install` while the MJCF is being built (from
    `_load_model`), `setup_references` once the sim is compiled, `reset` from
    `_reset_internal` (after the objects are placed), `drive` from `_pre_action` (every
    physics substep).
    """

    def __init__(self, cfg: dict[str, Any], name: str = "moving_target_carrier") -> None:
        self.cfg = cfg
        self.name = name
        self.speed = float(cfg["speed_mps"])
        self.amplitude = float(cfg["amplitude_m"])
        if cfg.get("trajectory", "linear") != "linear":
            raise ValueError(f"unsupported moving_target trajectory {cfg.get('trajectory')!r}")
        self.direction = np.array([1.0, 0.0])
        self.phase0 = 0.0
        self.start_xy = np.zeros(2)
        self._t0: float | None = None
        self._qpos_addr: tuple[int, int] | None = None
        self._qvel_addr: tuple[int, int] | None = None

    # ----------------------- model building -----------------------

    def install(self, worldbody: Any, target: Any, table_top_z: float) -> None:
        """Append the slab to `worldbody` (an MJCF element) under `target` (a robosuite
        MujocoObject) and let the target's collision geoms touch it."""
        bit = str(CARRIER_CONTACT_BIT)
        for geom_name in target.contact_geoms:
            geom = find_elements(target.get_obj(), tags="geom", attribs={"name": geom_name})
            if geom is None:
                continue
            conaffinity = int(geom.get("conaffinity", "1")) | CARRIER_CONTACT_BIT
            geom.set("conaffinity", str(conaffinity))

        half = float(self.cfg["carrier_half_size_m"])
        body = new_body(
            name=self.name,
            pos=[0.0, 0.0, table_top_z + CARRIER_CLEARANCE_M - CARRIER_HALF_THICKNESS_M],
        )
        body.append(new_joint(name=f"{self.name}_x", type="slide", axis="1 0 0", damping="0", armature="0"))
        body.append(new_joint(name=f"{self.name}_y", type="slide", axis="0 1 0", damping="0", armature="0"))
        body.append(
            new_geom(
                name=f"{self.name}_g0",
                type="box",
                size=[half, half, CARRIER_HALF_THICKNESS_M],
                group=0,
                contype=bit,
                conaffinity=bit,
                friction=f"{float(self.cfg['friction'])} 0.005 0.0001",
                # Heavy: contact forces from the object must not visibly perturb the slab
                # between two kinematic writes.
                density="10000",
                rgba="0 0 1 0",
            )
        )
        worldbody.append(body)

    def setup_references(self, sim: Any) -> None:
        self._qpos_addr = (
            sim.model.get_joint_qpos_addr(f"{self.name}_x"),
            sim.model.get_joint_qpos_addr(f"{self.name}_y"),
        )
        self._qvel_addr = (
            sim.model.get_joint_qvel_addr(f"{self.name}_x"),
            sim.model.get_joint_qvel_addr(f"{self.name}_y"),
        )
        self.body_id = sim.model.body_name2id(self.name)

    # ----------------------- episode -----------------------

    def swept_segment(self, start_xy: np.ndarray, direction: np.ndarray, phase0: float) -> tuple[np.ndarray, np.ndarray]:
        """World-xy end points of the path the object sweeps from `start_xy`."""
        s0, _ = _triangle(phase0, self.amplitude)
        return start_xy + (-self.amplitude - s0) * direction, start_xy + (self.amplitude - s0) * direction

    def _clearance(self, a: np.ndarray, b: np.ndarray, obstacles: Sequence[tuple[Any, float]]) -> float:
        """Smallest margin of the segment a-b to the table edge and to every obstacle
        (negative = violated)."""
        edge = self.table_half_xy - float(self.cfg["table_margin_m"])
        margins = [float(np.min(edge - np.abs(np.stack([a, b]) - self.table_center_xy)))]
        for xy, radius in obstacles:
            d = _segment_point_distance(a, b, np.asarray(xy, dtype=np.float64)[:2])
            margins.append(d - float(radius) - float(self.cfg["obstacle_margin_m"]))
        return min(margins)

    def reset(
        self,
        sim: Any,
        rng: np.random.Generator,
        start_xy: Any = None,
        obstacles: Sequence[tuple[Any, float]] = (),
        attempts: int = 64,
        table_center_xy: Any = (0.0, 0.0),
        table_half_xy: Any = (TABLE_HALF_SIZE_M, TABLE_HALF_SIZE_M),
    ) -> None:
        """Draw this episode's direction and start phase (rejecting sweeps that leave the
        table or cross an obstacle; after `attempts` draws the best one is kept), park the
        slab at the origin. The clock starts at the first `drive` call, so settling steps that
        bypass `_pre_action` do not eat into the trajectory."""
        self.start_xy = np.zeros(2) if start_xy is None else np.asarray(start_xy, dtype=np.float64)[:2].copy()
        self.table_center_xy = np.asarray(table_center_xy, dtype=np.float64)[:2]
        self.table_half_xy = np.asarray(table_half_xy, dtype=np.float64)[:2]
        best: tuple[float, np.ndarray, float] | None = None
        for _ in range(attempts):
            angle = float(rng.uniform(0.0, 2.0 * np.pi))
            direction = np.array([np.cos(angle), np.sin(angle)])
            phase0 = float(rng.uniform(0.0, 4.0 * self.amplitude))
            a, b = self.swept_segment(self.start_xy, direction, phase0)
            margin = self._clearance(a, b, obstacles)
            if best is None or margin > best[0]:
                best = (margin, direction, phase0)
            if margin >= 0.0:
                break
        assert best is not None
        self.clearance_m, self.direction, self.phase0 = best
        self._t0 = None
        assert self._qpos_addr is not None and self._qvel_addr is not None
        for addr in self._qpos_addr:
            sim.data.qpos[addr] = 0.0
        for addr in self._qvel_addr:
            sim.data.qvel[addr] = 0.0

    def displacement(self, elapsed_s: float) -> tuple[np.ndarray, np.ndarray]:
        """(xy displacement from the start spot, xy velocity) `elapsed_s` after the clock
        started."""
        start, _ = _triangle(self.phase0, self.amplitude)
        along, sign = _triangle(self.phase0 + self.speed * elapsed_s, self.amplitude)
        return (along - start) * self.direction, sign * self.speed * self.direction

    def elapsed(self, sim: Any) -> float:
        return 0.0 if self._t0 is None else float(sim.data.time) - self._t0

    def drive(self, sim: Any) -> None:
        """Write the slab's position and velocity for the current sim time. Call before each
        physics step (robosuite's `_pre_action`)."""
        if self._t0 is None:
            self._t0 = float(sim.data.time)
        offset, velocity = self.displacement(self.elapsed(sim))
        assert self._qpos_addr is not None and self._qvel_addr is not None
        for i in range(2):
            sim.data.qpos[self._qpos_addr[i]] = offset[i]
            sim.data.qvel[self._qvel_addr[i]] = velocity[i]

    def status(self, sim: Any) -> dict[str, Any]:
        offset, velocity = self.displacement(self.elapsed(sim))
        return {
            "speed_mps": self.speed,
            "amplitude_m": self.amplitude,
            "direction_xy": self.direction.tolist(),
            "start_xy": self.start_xy.tolist(),
            "clearance_m": float(getattr(self, "clearance_m", 0.0)),
            "elapsed_s": self.elapsed(sim),
            "displacement_xy": offset.tolist(),
            "velocity_xy": velocity.tolist(),
        }


def build_carrier(
    variation_config: dict[str, Any], worldbody: Any, target: Any, table_top_z: float
) -> MovingTargetCarrier | None:
    """Install a carrier for `target` if the resolved variation asks for one. Call from the
    env's `_load_model` after the task model is assembled."""
    cfg = moving_target_config(variation_config)
    if cfg is None:
        return None
    carrier = MovingTargetCarrier(cfg)
    carrier.install(worldbody, target, table_top_z)
    return carrier


class MovingTargetMixin:
    """The robosuite-side plumbing of one moving target, shared by the `*Variants` envs.

    Mix in BEFORE VariantMixin (`class XVariants(MovingTargetMixin, VariantMixin, Task)`), so
    the carrier's reset runs after VariantMixin's whole reset, distractors placed and the
    camera moved, and the obstacle positions it reads are this episode's. Set `MOVING_TARGET_ATTR`
    to the attribute holding the target MujocoObject (or override `_moving_target_object`),
    call `_install_moving_target()` at the end of `_load_model`, and optionally override
    `_moving_target_obstacles()` (world xy, radius) for things the sweep must not cross. The
    hooks below drive the carrier; `moving_target_status()` reports it (None when static).
    """

    MOVING_TARGET_ATTR: str | None = None

    def _moving_target_object(self) -> Any:
        if self.MOVING_TARGET_ATTR is None:
            raise NotImplementedError("set MOVING_TARGET_ATTR or override _moving_target_object")
        return getattr(self, self.MOVING_TARGET_ATTR)

    def _moving_target_obstacles(self) -> list[tuple[Any, float]]:
        return []

    def _install_moving_target(self) -> None:
        self._moving_target = build_carrier(
            self.variation_config, self.model.worldbody, self._moving_target_object(), float(self.table_offset[2])
        )

    @property
    def moving_target(self) -> MovingTargetCarrier | None:
        return getattr(self, "_moving_target", None)

    def _moving_target_start_xy(self) -> np.ndarray:
        body = self.sim.model.body_name2id(self._moving_target_object().root_body)
        return np.array(self.sim.data.body_xpos[body][:2])

    def _setup_references(self) -> None:
        super()._setup_references()
        if self.moving_target is not None:
            self.moving_target.setup_references(self.sim)

    def _reset_internal(self) -> None:
        super()._reset_internal()
        if self.moving_target is not None:
            self.sim.forward()
            self.moving_target.reset(
                self.sim,
                self.rng,
                start_xy=self._moving_target_start_xy(),
                obstacles=self._moving_target_obstacles(),
                table_center_xy=np.asarray(self.table_offset, dtype=np.float64)[:2],
                table_half_xy=np.asarray(self.table_full_size, dtype=np.float64)[:2] / 2.0,
            )

    def _pre_action(self, action, policy_step: bool = False) -> None:
        # Every physics substep, before sim.step: the carrier's pose/velocity for this instant.
        if self.moving_target is not None:
            self.moving_target.drive(self.sim)
        super()._pre_action(action, policy_step)

    def moving_target_status(self) -> dict[str, Any] | None:
        """Direction, speed and current displacement of the moving object; None when static."""
        if self.moving_target is None:
            return None
        return self.moving_target.status(self.sim)


__all__ = [
    "CARRIER_CLEARANCE_M",
    "CARRIER_CONTACT_BIT",
    "MOVING_TARGET_DEFAULTS",
    "MOVING_TARGET_KEY",
    "MOVING_TARGET_PRESETS",
    "MovingTargetCarrier",
    "MovingTargetMixin",
    "build_carrier",
    "is_moving_target_preset",
    "moving_target_config",
    "moving_target_sentence",
]
