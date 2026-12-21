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

Trajectory (`trajectory: "random"`, presets `moving_target_random` / `moving_target_random_fast`,
and with every mover walking `moving_all_random` / `moving_all_random_fast`):
a random walk instead of a straight line. The path is a chain of straight legs at constant
speed; each leg lasts U(`turn_min_s`, `turn_max_s`) seconds of sim time (capped so a leg is no longer
than `amplitude_m`: 0.5-1.0 s at 10 cm/s) and takes a fresh random
heading, accepted only if the leg ends within `amplitude_m` of the start spot and keeps the same
table-edge / obstacle clearance as the linear sweep (otherwise the best of 32 headings is kept,
so near a peg the object can stray a few cm further). The whole path (`horizon_s` of legs) is
drawn at reset from the same seeded rng, so a seeded trial meets the same path every time. The
object cannot be predicted from its recent motion; it has to be tracked.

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
    # Everything that rests on the table moves, each object on its own carrier with its own
    # random direction and phase (the task's target, plus whatever the env lists in
    # `_moving_secondary_objects` / `_moving_secondary_bodies`: a base cube, the pegs, the
    # distractors). Same speed for all.
    "moving_all_slow": {MOVING_TARGET_KEY: {"speed_mps": 0.03, "move_all": True}},
    "moving_all_fast": {MOVING_TARGET_KEY: {"speed_mps": 0.06, "move_all": True}},
    # Random walk (see the module docstring): a new random heading every 0.5-1.5 s.
    "moving_target_random": {MOVING_TARGET_KEY: {"speed_mps": 0.06, "trajectory": "random"}},
    "moving_target_random_fast": {MOVING_TARGET_KEY: {"speed_mps": 0.10, "trajectory": "random"}},
    # Random walk for every mover (moving_all_* + trajectory "random"); paths are kept apart in
    # time (no two movers at the same spot at the same moment), not as swept regions.
    "moving_all_random": {MOVING_TARGET_KEY: {"speed_mps": 0.06, "trajectory": "random", "move_all": True}},
    "moving_all_random_fast": {MOVING_TARGET_KEY: {"speed_mps": 0.10, "trajectory": "random", "move_all": True}},
}

MOVING_TARGET_DEFAULTS: dict[str, Any] = {
    "speed_mps": 0.03,
    "amplitude_m": 0.10,
    "trajectory": "linear",
    # trajectory "random": leg duration range and how much path to draw at reset (s of sim time).
    "turn_min_s": 0.5,
    "turn_max_s": 1.5,
    "horizon_s": 300.0,
    # Half extents of the slab (x, y). 0.30 m covers a +-10 cm path anywhere in every task's
    # sampling region with margin on a 0.8 m table.
    "carrier_half_size_m": 0.30,
    # Sliding friction between slab and object; the Lift cube's own geom friction is 1.0.
    "friction": 1.0,
    # Keep the swept segment this far inside the table edge, and this far from obstacles
    # (added to the obstacle's own radius).
    "table_margin_m": 0.08,
    "obstacle_margin_m": 0.02,
    # moving_all_*: also move the env's secondary objects / bodies.
    "move_all": False,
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


def moving_target_random_sentence(subject: str, cm_per_s: int, *, extra: str = "") -> str:
    """Prompt text for the moving_target_random* presets (random-walk trajectory). The turn
    interval follows random_walk_legs: 0.5-1.5 s, capped at amplitude / speed (10 cm / speed)."""
    longest = min(1.5, 10.0 / cm_per_s)
    every = f"0.5 to {longest:g} second" + ("" if longest == 1 else "s")
    text = (
        f" {subject} is moving unpredictably: it slides across the table at roughly {cm_per_s} cm"
        f" per second and turns to a new random direction every {every}, staying within"
        " about 10 cm of where it started, and it keeps moving while the robot acts. Robot motions"
        " (any goto / move call, opening or closing a gripper) take simulated time (up to a few"
        " seconds each) during which it keeps moving; perception calls (sample_grasp_pose,"
        " get_object_pose, get_observation) take no simulated time, so two perceptions with no"
        " motion in between see the same position. Its future path cannot be predicted from its"
        " past motion: perceive it again right before grasping."
    )
    return text + (" " + extra if extra else "")


def random_walk_legs(
    rng: np.random.Generator,
    *,
    speed: float,
    radius: float,
    turn_s: tuple[float, float],
    horizon_s: float,
    clearance: Any,
    tries: int = 32,
) -> list[tuple[float, np.ndarray, np.ndarray]]:
    """Legs (start time s, start displacement xy, velocity xy) of a random walk from the origin.
    Each leg lasts U(*turn_s) s, capped at radius / speed, at `speed` along a random heading; a
    heading is accepted if the leg ends within `radius` of the origin and `clearance(a, b, t0, t1)`
    (margin of the displacement segment a-b, travelled from time t0 to t1, to the table edge,
    the obstacles and the other movers; negative = violated) is non-negative, otherwise the best
    of `tries` headings is kept."""
    legs: list[tuple[float, np.ndarray, np.ndarray]] = []
    t, p = 0.0, np.zeros(2)
    while t < horizon_s:
        # A leg no longer than `radius`, so from any point inside the disc some heading (towards
        # the centre) ends inside it: at 0.10 m/s the 1.5 s cap becomes 1.0 s.
        duration = min(float(rng.uniform(*turn_s)), radius / speed)
        best: tuple[float, np.ndarray] | None = None
        for _ in range(tries):
            angle = float(rng.uniform(0.0, 2.0 * np.pi))
            v = speed * np.array([np.cos(angle), np.sin(angle)])
            q = p + v * duration
            margin = min(radius - float(np.linalg.norm(q)), float(clearance(p, q, t, t + duration)))
            if best is None or margin > best[0]:
                best = (margin, v)
            if margin >= 0.0:
                break
        assert best is not None
        legs.append((t, p.copy(), best[1]))
        p = p + best[1] * duration
        t += duration
    return legs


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


def _segments_intersect(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> bool:
    def cross(o: np.ndarray, p: np.ndarray, q: np.ndarray) -> float:
        return float((p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0]))

    d1, d2, d3, d4 = cross(c, d, a), cross(c, d, b), cross(a, b, c), cross(a, b, d)
    return (d1 * d2 < 0.0) and (d3 * d4 < 0.0)


def _segment_segment_distance(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> float:
    if _segments_intersect(a, b, c, d):
        return 0.0
    return min(
        _segment_point_distance(a, b, c),
        _segment_point_distance(a, b, d),
        _segment_point_distance(c, d, a),
        _segment_point_distance(c, d, b),
    )


class MovingTargetCarrier:
    """The hidden slab under one target object and its trajectory. One per moving object.

    Lifecycle, mirroring robosuite's: `install` while the MJCF is being built (from
    `_load_model`), `setup_references` once the sim is compiled, `reset` from
    `_reset_internal` (after the objects are placed), `drive` from `_pre_action` (every
    physics substep).
    """

    def __init__(
        self,
        cfg: dict[str, Any],
        name: str = "moving_target_carrier",
        contact_bit: int = CARRIER_CONTACT_BIT,
        radius_m: float = 0.0,
    ) -> None:
        self.cfg = cfg
        self.name = name
        # Each carrier of a scene gets its own contact bit, so two slabs never touch each other
        # and an object only rides on its own slab.
        self.contact_bit = int(contact_bit)
        # Footprint radius of what this carrier moves, for keeping other movers' paths clear.
        self.radius_m = float(radius_m)
        self.segment: tuple[np.ndarray, np.ndarray] | None = None
        self.speed = float(cfg["speed_mps"])
        self.amplitude = float(cfg["amplitude_m"])
        self.trajectory = cfg.get("trajectory", "linear")
        if self.trajectory not in ("linear", "random"):
            raise ValueError(f"unsupported moving_target trajectory {cfg.get('trajectory')!r}")
        self.direction = np.array([1.0, 0.0])
        self.phase0 = 0.0
        self.start_xy = np.zeros(2)
        self._legs: list[tuple[float, np.ndarray, np.ndarray]] = []
        self._leg_starts = np.zeros(0)
        self._t0: float | None = None
        self._qpos_addr: tuple[int, int] | None = None
        self._qvel_addr: tuple[int, int] | None = None

    # ----------------------- model building -----------------------

    def install(self, worldbody: Any, target: Any, table_top_z: float, center_xy: Any = (0.0, 0.0)) -> None:
        """Append the slab to `worldbody` (an MJCF element) under `target` (a robosuite
        MujocoObject) and let the target's collision geoms touch it. The slab body sits at
        the table centre `center_xy`; the slide joints are relative to it."""
        bit = str(self.contact_bit)
        for geom_name in target.contact_geoms:
            geom = find_elements(target.get_obj(), tags="geom", attribs={"name": geom_name})
            if geom is None:
                continue
            conaffinity = int(geom.get("conaffinity", "1")) | self.contact_bit
            geom.set("conaffinity", str(conaffinity))

        half = float(self.cfg["carrier_half_size_m"])
        body = new_body(
            name=self.name,
            pos=[float(center_xy[0]), float(center_xy[1]), table_top_z + CARRIER_CLEARANCE_M - CARRIER_HALF_THICKNESS_M],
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

    def install_on_body(self, body: Any) -> None:
        """Drive an existing fixed body (a peg, an arena fixture) instead of a slab: give it x/y
        slide joints, so its pose is written kinematically like the slab's. The body keeps its
        own geoms and contacts; qpos 0 is its MJCF position. No z joint, so gravity cannot move
        it; whatever rests on or around it is pushed by its contacts."""
        self.body_name = body.get("name")
        body.append(new_joint(name=f"{self.name}_x", type="slide", axis="1 0 0", damping="0", armature="0"))
        body.append(new_joint(name=f"{self.name}_y", type="slide", axis="0 1 0", damping="0", armature="0"))

    def setup_references(self, sim: Any) -> None:
        self._qpos_addr = (
            sim.model.get_joint_qpos_addr(f"{self.name}_x"),
            sim.model.get_joint_qpos_addr(f"{self.name}_y"),
        )
        self._qvel_addr = (
            sim.model.get_joint_qvel_addr(f"{self.name}_x"),
            sim.model.get_joint_qvel_addr(f"{self.name}_y"),
        )
        # The slab's body, or the driven body for `install_on_body`.
        self.body_id = sim.model.body_name2id(getattr(self, "body_name", None) or self.name)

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
        for obstacle in obstacles:
            if len(obstacle) == 3:
                # Another mover's swept segment (end, end, radius): keep the two paths apart.
                p, q, radius = obstacle
                d = _segment_segment_distance(a, b, np.asarray(p, dtype=np.float64)[:2], np.asarray(q, dtype=np.float64)[:2])
            else:
                xy, radius = obstacle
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
        movers: Sequence["MovingTargetCarrier"] = (),
    ) -> None:
        """`movers` (trajectory "random" only): carriers whose random walk is already drawn; this
        one's walk keeps `radius_m + mover.radius_m` (+ obstacle margin) from each of them at
        every moment.

        Draw this episode's direction and start phase (rejecting sweeps that leave the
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
        self.segment = self.swept_segment(self.start_xy, self.direction, self.phase0)
        if self.trajectory == "random":
            self._legs = random_walk_legs(
                rng,
                speed=self.speed,
                radius=self.amplitude,
                turn_s=(float(self.cfg["turn_min_s"]), float(self.cfg["turn_max_s"])),
                horizon_s=float(self.cfg["horizon_s"]),
                clearance=lambda a, b, t0, t1: min(
                    self._clearance(self.start_xy + a, self.start_xy + b, obstacles),
                    self._mover_clearance(a, b, t0, t1, movers),
                ),
            )
            self._leg_starts = np.array([leg[0] for leg in self._legs])
        self._t0 = None
        assert self._qpos_addr is not None and self._qvel_addr is not None
        for addr in self._qpos_addr:
            sim.data.qpos[addr] = 0.0
        for addr in self._qvel_addr:
            sim.data.qvel[addr] = 0.0

    def _mover_clearance(
        self, a: np.ndarray, b: np.ndarray, t0: float, t1: float, movers: Sequence["MovingTargetCarrier"]
    ) -> float:
        """Smallest margin between this leg (displacement a -> b over [t0, t1]) and every mover in
        `movers` at the same moments, sampled every 25 ms (at 10 cm/s two movers close by at
        most 5 mm between samples)."""
        if not movers:
            return np.inf
        ts = np.linspace(t0, t1, max(2, int(np.ceil((t1 - t0) / 0.025)) + 1))
        mine = self.start_xy + a + np.outer((ts - t0) / max(t1 - t0, 1e-9), b - a)
        margin = np.inf
        for other in movers:
            theirs = other.start_xy + other.displacement_many(ts)
            d = float(np.min(np.linalg.norm(mine - theirs, axis=1)))
            margin = min(margin, d - self.radius_m - other.radius_m - float(self.cfg["obstacle_margin_m"]))
        return margin

    def displacement_many(self, ts: np.ndarray) -> np.ndarray:
        """Displacements (n, 2) at the times `ts` (trajectory "random" only)."""
        idx = np.maximum(np.searchsorted(self._leg_starts, ts, side="right") - 1, 0)
        t0 = self._leg_starts[idx]
        p0 = np.stack([self._legs[i][1] for i in idx])
        v = np.stack([self._legs[i][2] for i in idx])
        return p0 + v * (ts - t0)[:, None]

    def displacement(self, elapsed_s: float) -> tuple[np.ndarray, np.ndarray]:
        """(xy displacement from the start spot, xy velocity) `elapsed_s` after the clock
        started."""
        if self.trajectory == "random":
            i = max(0, int(np.searchsorted(self._leg_starts, elapsed_s, side="right")) - 1)
            t0, p0, v = self._legs[i]
            return p0 + v * (elapsed_s - t0), v.copy()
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
            "trajectory": self.trajectory,
            "amplitude_m": self.amplitude,
            "direction_xy": self.direction.tolist(),
            "start_xy": self.start_xy.tolist(),
            "name": self.name,
            "clearance_m": float(getattr(self, "clearance_m", 0.0)),
            "elapsed_s": self.elapsed(sim),
            "displacement_xy": offset.tolist(),
            "velocity_xy": velocity.tolist(),
        }


def build_carrier(  # kept for callers outside the mixin; the mixin builds its carriers itself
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
    """The robosuite-side plumbing of the moving objects, shared by the `*Variants` envs.

    Mix in BEFORE VariantMixin (`class XVariants(MovingTargetMixin, VariantMixin, Task)`), so
    the carriers' reset runs after VariantMixin's whole reset, distractors placed and the
    camera moved, and the obstacle positions it reads are this episode's. Set `MOVING_TARGET_ATTR`
    to the attribute holding the target MujocoObject (or override `_moving_target_object`;
    returning None means no target carrier, only secondaries), call `_install_moving_target()`
    at the end of `_load_model`, and optionally override `_moving_target_obstacles()` (world
    xy, radius) for things the target's sweep must not cross.

    moving_all_* presets (cfg `move_all`) also move, each on its own carrier with its own
    contact bit, direction and phase:
      - `_moving_secondary_objects()`: MujocoObjects resting on the table (default: the
        VariantMixin distractors); each gets a hidden slab like the target.
      - `_moving_secondary_bodies()`: names of fixed MJCF bodies (pegs) that get x/y slide
        joints and are driven directly.
    Paths are drawn in order (target first): each later path keeps clear of every earlier
    one (segment-to-segment, the two footprint radii plus the margin) and of the static
    obstacles `_moving_secondary_obstacles(name)` lists. `_moving_object_radius(obj_or_name)`
    gives the footprint radius (default 0.03 m).
    """

    MOVING_TARGET_ATTR: str | None = None
    MOVING_TARGET_RADIUS_M: float = 0.03
    # Direction draws per mover before keeping the least bad one.
    _MOVING_TARGET_ATTEMPTS: int = 64

    def _moving_table_half_xy(self) -> np.ndarray:
        """Half extents of the table top the sweeps must stay on (envs with a narrower arena
        than `table_full_size`, like two_arm_handover's, override this)."""
        return np.asarray(self.table_full_size, dtype=np.float64)[:2] / 2.0

    def _moving_target_object(self) -> Any:
        if self.MOVING_TARGET_ATTR is None:
            raise NotImplementedError("set MOVING_TARGET_ATTR or override _moving_target_object")
        return getattr(self, self.MOVING_TARGET_ATTR)

    def _moving_target_obstacles(self) -> list[tuple[Any, float]]:
        return []

    def _moving_secondary_objects(self) -> list[Any]:
        return list(getattr(self, "distractor_objects", []) or [])

    def _moving_secondary_bodies(self) -> list[str]:
        return []

    def _moving_secondary_obstacles(self, name: str) -> list[tuple[Any, float]]:
        return []

    def _moving_object_radius(self, obj: Any) -> float:
        return 0.03

    def _install_moving_target(self) -> None:
        cfg = moving_target_config(self.variation_config)
        self._moving_target = None
        self._moving_secondaries: list[tuple[MovingTargetCarrier, Any, str]] = []
        if cfg is None:
            return
        target = self._moving_target_object()
        table_z = float(self.table_offset[2])
        center_xy = np.asarray(self.table_offset, dtype=np.float64)[:2]
        bit = CARRIER_CONTACT_BIT
        if target is not None:
            self._moving_target = MovingTargetCarrier(cfg, radius_m=self.MOVING_TARGET_RADIUS_M, contact_bit=bit)
            self._moving_target.install(self.model.worldbody, target, table_z, center_xy)
            bit <<= 1
        if not cfg.get("move_all"):
            return
        for i, obj in enumerate(self._moving_secondary_objects()):
            carrier = MovingTargetCarrier(
                cfg, name=f"moving_secondary_carrier{i}", contact_bit=bit, radius_m=self._moving_object_radius(obj)
            )
            carrier.install(self.model.worldbody, obj, table_z, center_xy)
            self._moving_secondaries.append((carrier, obj, "object"))
            bit <<= 1
        for name in self._moving_secondary_bodies():
            body = find_elements(self.model.worldbody, tags="body", attribs={"name": name}, return_first=True)
            if body is None:
                raise ValueError(f"moving_all: no body named {name!r} in the model")
            carrier = MovingTargetCarrier(cfg, name=f"moving_body_{name}", radius_m=self._moving_object_radius(name))
            carrier.install_on_body(body)
            self._moving_secondaries.append((carrier, name, "body"))
        if bit > (1 << 30):
            raise ValueError("moving_all: too many carriers for the 32 contact bits")

    @property
    def moving_target(self) -> MovingTargetCarrier | None:
        return getattr(self, "_moving_target", None)

    @property
    def moving_secondaries(self) -> list[MovingTargetCarrier]:
        return [c for c, _, _ in getattr(self, "_moving_secondaries", [])]

    def _all_movers(self) -> list[MovingTargetCarrier]:
        movers = [self.moving_target] if self.moving_target is not None else []
        return movers + self.moving_secondaries

    def _moving_target_start_xy(self) -> np.ndarray:
        body = self.sim.model.body_name2id(self._moving_target_object().root_body)
        return np.array(self.sim.data.body_xpos[body][:2])

    def _setup_references(self) -> None:
        super()._setup_references()
        for carrier in self._all_movers():
            carrier.setup_references(self.sim)

    def _reset_internal(self) -> None:
        super()._reset_internal()
        self._reset_moving_carriers()

    def _reset_moving_carriers(self) -> None:
        """Draw every mover's path from where its object/body is now. Runs at the end of
        `_reset_internal`; an env that places things after that (nut_disassembly seats the nut
        on a shifted peg) overrides this to do nothing and calls it itself afterwards."""
        movers = self._all_movers()
        if not movers:
            return
        self.sim.forward()
        table = dict(
            table_center_xy=np.asarray(self.table_offset, dtype=np.float64)[:2],
            table_half_xy=self._moving_table_half_xy(),
            attempts=self._MOVING_TARGET_ATTEMPTS,
        )
        segments: list[tuple[np.ndarray, np.ndarray, float]] = []
        random_all = movers[0].trajectory == "random" and bool(self.moving_secondaries)
        if random_all:
            # moving_all_random*: every mover walks at random, so a mover's start spot is no
            # obstacle for the whole episode; instead each walk keeps clear of the earlier walks
            # moment by moment (carrier.reset `movers`). Other obstacles stay.
            spots = [self._moving_target_start_xy()] if self.moving_target is not None else []
            for _, ref, kind in self._moving_secondaries:
                body = ref.root_body if kind == "object" else ref
                spots.append(np.array(self.sim.data.body_xpos[self.sim.model.body_name2id(body)][:2]))

            def static_only(obstacles: Any) -> list:
                return [
                    o for o in obstacles
                    if len(o) == 3 or min(np.linalg.norm(np.asarray(o[0], dtype=np.float64)[:2] - s) for s in spots) > 0.005
                ]
        drawn: list[MovingTargetCarrier] = []
        if self.moving_target is not None:
            obstacles = self._moving_target_obstacles()
            self.moving_target.reset(
                self.sim,
                self.rng,
                start_xy=self._moving_target_start_xy(),
                obstacles=static_only(obstacles) if random_all else obstacles,
                **table,
            )
            segments.append((*self.moving_target.segment, self.moving_target.radius_m))
            drawn.append(self.moving_target)
        for carrier, ref, kind in getattr(self, "_moving_secondaries", []):
            if kind == "object":
                body_id = self.sim.model.body_name2id(ref.root_body)
                key = ref.name
            else:
                body_id = self.sim.model.body_name2id(ref)
                key = ref
            start_xy = np.array(self.sim.data.body_xpos[body_id][:2])
            obstacles = list(self._moving_secondary_obstacles(key))
            if random_all:
                carrier.reset(self.sim, self.rng, start_xy=start_xy, obstacles=static_only(obstacles),
                              movers=list(drawn), **table)
            else:
                # Earlier movers' paths; the radius is the sum of both footprints.
                obstacles += [(a, b, r + carrier.radius_m) for a, b, r in segments]
                carrier.reset(self.sim, self.rng, start_xy=start_xy, obstacles=obstacles, **table)
            segments.append((*carrier.segment, carrier.radius_m))
            drawn.append(carrier)
        self.sim.forward()

    def _pre_action(self, action, policy_step: bool = False) -> None:
        # Every physics substep, before sim.step: each carrier's pose/velocity for this instant.
        for carrier in self._all_movers():
            carrier.drive(self.sim)
        super()._pre_action(action, policy_step)

    def moving_target_status(self) -> dict[str, Any] | None:
        """Direction, speed and current displacement of the moving object(s); None when static.
        Secondary movers (moving_all_*) are listed under "secondaries"."""
        if not self._all_movers():
            return None
        status: dict[str, Any] = dict(self.moving_target.status(self.sim)) if self.moving_target is not None else {}
        if self.moving_secondaries:
            status["secondaries"] = [c.status(self.sim) for c in self.moving_secondaries]
        return status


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
