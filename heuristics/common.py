"""Helpers shared by the hard-coded S3 solvers in heuristics/<task>/solver_s3.py.

Solvers are served to the sandbox as one self-contained code block: the static-solver stub
(capx/serving/static_solver_server.py) replaces each solver's
``from heuristics.common import *`` line with this file's contents, so nothing here may rely
on being a real module (no relative imports, no ``from __future__``). Only the exact,
behaviour-neutral duplicates live here; task-specific perception stays in each solver.
"""

import json
import re
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation


def to_jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    return value


def make_recorder(
    tag: str,
    trace: list,
    artifact_dir: "Path | None" = None,
    json_lines: bool = False,
) -> Callable[..., None]:
    """Return a ``record(event, **values)`` that appends to ``trace`` and logs one line.

    json_lines=True prints ``[tag:s3] {json}``; otherwise ``[tag:s3] event: k=v, ...`` and,
    when artifact_dir is set, rewrites artifact_dir/trajectory_trace.json after each event.
    """

    def record(event: str, **values: Any) -> None:
        entry = {"event": event, **{key: to_jsonable(value) for key, value in values.items()}}
        trace.append(entry)
        if json_lines:
            print(f"[{tag}:s3] {json.dumps(entry)}", flush=True)
            return
        compact = ", ".join(f"{key}={value}" for key, value in entry.items() if key != "event")
        print(f"[{tag}:s3] {event}" + (f": {compact}" if compact else ""))
        if artifact_dir is not None:
            artifact_dir.mkdir(parents=True, exist_ok=True)
            (artifact_dir / "trajectory_trace.json").write_text(
                json.dumps(trace, indent=2) + "\n", encoding="utf-8"
            )

    return record


def depth_2d(depth: np.ndarray) -> np.ndarray:
    array = np.asarray(depth, dtype=np.float64)
    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[:, :, 0]
    if array.ndim != 2:
        raise ValueError(f"Expected a 2-D depth image, got {array.shape}")
    return array


def transform_points(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    points_array = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    homogeneous = np.column_stack([points_array, np.ones(len(points_array), dtype=np.float64)])
    return (np.asarray(transform, dtype=np.float64) @ homogeneous.T).T[:, :3]


def matrix_to_quaternion_wxyz(matrix: np.ndarray) -> np.ndarray:
    quaternion_xyzw = Rotation.from_matrix(np.asarray(matrix, dtype=np.float64)).as_quat()
    return quaternion_xyzw[[3, 0, 1, 2]]


def safe_name(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", value).strip("_")


def component_detections(
    mask: np.ndarray, points_base: np.ndarray, min_mask_pixels: int
) -> list:
    """Connected components of ``mask`` with their pixel box, XY centre and top-surface z."""
    labels, count = ndimage.label(mask)
    detections = []
    height, width = mask.shape
    for component_id in range(1, count + 1):
        component = labels == component_id
        pixels = int(component.sum())
        if pixels < min_mask_pixels:
            continue
        rows, cols = np.nonzero(component)
        cluster_points = points_base.reshape(height, width, 3)[component]
        center_xy = cluster_points[:, :2].mean(axis=0)
        top_z = float(np.quantile(cluster_points[:, 2], 0.90))
        detections.append(
            {
                "mask": component,
                "box": [float(cols.min()), float(rows.min()),
                        float(cols.max() + 1), float(rows.max() + 1)],
                "pixels": pixels,
                "center_xy": center_xy,
                "top_z": top_z,
            }
        )
    return detections


# Franka Panda joint limits (rad). The IK service warm-starts from its previous answer and
# can settle on a wrist-flipped branch pinned against the q5/q6 limits (q5 ~ +-2.75,
# q6 ~ 3.61) whose hand is centimetres off the target and tilted ~40 deg; solvers that have
# an equivalent pose available (symmetric gripper, symmetric part) use this to reject it.
FRANKA_JOINT_LOWER_RAD = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
FRANKA_JOINT_UPPER_RAD = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
WRIST_FLIP_Q5_RAD = 2.4
WRIST_FLIP_Q6_RAD = 3.3


def franka_ik_margin(joints: np.ndarray) -> float:
    """Smallest distance of a 7-joint solution to a joint limit; -1 for the wrist-flipped branch."""
    joints = np.asarray(joints, dtype=np.float64).reshape(7)
    margin = float(np.minimum(joints - FRANKA_JOINT_LOWER_RAD, FRANKA_JOINT_UPPER_RAD - joints).min())
    if joints[5] > WRIST_FLIP_Q6_RAD or abs(joints[4]) > WRIST_FLIP_Q5_RAD:
        margin = min(margin, -1.0)
    return margin


def quaternion_wxyz_flipped(quaternion_wxyz: np.ndarray) -> np.ndarray:
    """The same gripper pose turned 180 deg about its approach (z) axis: identical for a
    parallel gripper and for a part with 2-fold symmetry about that axis."""
    rotation = Rotation.from_quat(np.asarray(quaternion_wxyz, dtype=np.float64)[[1, 2, 3, 0]]).as_matrix()
    return matrix_to_quaternion_wxyz(rotation @ np.diag([-1.0, -1.0, 1.0]))


def solve_ik_symmetric(
    solve_ik_fn: Callable[..., Any],
    position: np.ndarray,
    quaternion_wxyz: np.ndarray,
    preferred: int = 0,
    min_margin: float = 0.10,
    attempts: int = 2,
) -> tuple[np.ndarray, int, float]:
    """IK for ``position``/``quaternion_wxyz`` or its 180-deg twin, trying ``preferred``
    first: the first answer clear of the joint limits (margin >= min_margin, not the
    wrist-flipped branch), else the best-margin one. Returns (joints, twin index, margin)."""
    candidates = [np.asarray(quaternion_wxyz, dtype=np.float64), quaternion_wxyz_flipped(quaternion_wxyz)]
    best: tuple[np.ndarray, int, float] | None = None
    for index in (preferred, 1 - preferred):
        for _ in range(attempts):
            joints = np.asarray(solve_ik_fn(np.asarray(position, dtype=np.float64), candidates[index]), dtype=np.float64).reshape(7)
            if not np.isfinite(joints).all():
                continue
            margin = franka_ik_margin(joints)
            if best is None or margin > best[2]:
                best = (joints, index, margin)
            if margin >= min_margin:
                return joints, index, margin
    if best is None:
        raise RuntimeError(f"IK returned non-finite joints for {position}")
    return best



# ----------------------- moving_target_* presets -----------------------

class MotionModel:
    """moving_target_* presets (capx/envs/simulators/variant_dynamic.py): position of the
    moving object along its line as a function of sim time, a triangle wave
    s(t) = E - g(v (t - t_r)), g(u) = | ((u + 2A) mod 4A) - 2A |, with E the turning point
    reached at t_r. Fitted to all samples at once (grid over v, t_r and A; E in closed form),
    so a sample interval that straddles a reversal does not bias the speed."""

    # The span is given by the task prompt ("about 20 cm"); a free amplitude is not
    # identifiable from 4-6 samples and a 1 cm error becomes 4-5 cm after one more leg. It is
    # only widened when the observed span says the object travels further.
    SPAN_M = 0.20
    MIN_SPEED_MPS = 0.005  # below this the object is treated as static
    SPEEDS = np.linspace(0.01, 0.12, 45)

    def __init__(self, samples: list, span_m: float | None = None) -> None:
        self.samples = samples
        self.AMPLITUDES = ((span_m or self.SPAN_M) / 2,)
        self.origin = np.asarray(samples[0][1][:2], dtype=np.float64)
        self.direction = np.array([1.0, 0.0])
        self.speed = 0.0
        self.amplitude = self.AMPLITUDES[0]
        self.turn_time = 0.0
        self.extreme = 0.0
        self.residual_m = 0.0
        self.n_reversals = 0
        self.static = True
        self.fitted = False
        self._fit()

    # ----------------------- fitting -----------------------

    def _fit(self) -> None:
        pts = np.array([p[:2] for _, p in self.samples], dtype=np.float64)
        times = np.array([t for t, _ in self.samples], dtype=np.float64)
        self.times = times
        if len(pts) < 2:
            return
        spread = pts - pts.mean(axis=0)
        _, _, vt = np.linalg.svd(spread, full_matrices=False)
        d = vt[0]
        if np.dot(d, pts[1] - pts[0]) < 0:
            d = -d
        self.direction = d / np.linalg.norm(d)
        s = (pts - self.origin) @ self.direction
        self.s = s
        w = np.diff(s) / np.maximum(np.diff(times), 1e-6)
        self.segment_speeds = w
        if len(w) == 0 or np.abs(w).max() < self.MIN_SPEED_MPS:
            return
        self.static = False
        signs = np.sign(w[np.abs(w) > 0.3 * np.abs(w).max()])
        self.n_reversals = int(np.sum(signs[1:] != signs[:-1]))
        if len(s) < 3:
            self.speed = float(np.abs(w).max())
            return
        amplitudes = list(self.AMPLITUDES)
        span_half = float(s.max() - s.min()) / 2
        if span_half > max(amplitudes):
            amplitudes.append(span_half)
        best = None
        for a in amplitudes:
            for v in self.SPEEDS:
                best = self._grid_step(best, a, v, times, s, n_turn=400)
        a, v, t_r = best[1], best[2], best[3]
        # refine locally
        for v2 in np.linspace(v - 0.0025, v + 0.0025, 21):
            best = self._grid_step(best, a, v2, times, s, n_turn=2000, centre=t_r, window=4 * a / v / 200)
        self.residual_m, self.amplitude, self.speed, self.turn_time, self.extreme = best
        self.fitted = True

    @staticmethod
    def _g(u: np.ndarray, a: float) -> np.ndarray:
        return np.abs(np.mod(u + 2 * a, 4 * a) - 2 * a)

    def _grid_step(self, best, a, v, times, s, n_turn, centre=None, window=None):
        period = 4 * a / v
        if centre is None:
            turns = times[-1] - np.linspace(0, period, n_turn, endpoint=False)
        else:
            turns = np.linspace(centre - window, centre + window, n_turn)
        g = self._g(v * (times[None, :] - turns[:, None]), a)  # (n_turn, N)
        e = np.mean(s[None, :] + g, axis=1)
        res = np.sqrt(np.mean((s[None, :] - (e[:, None] - g)) ** 2, axis=1))
        k = int(np.argmin(res))
        cand = (float(res[k]), float(a), float(v), float(turns[k]), float(e[k]))
        return cand if best is None or cand[0] < best[0] else best

    # ----------------------- prediction -----------------------

    def s_at(self, t: float) -> float:
        if self.static or not hasattr(self, "s"):
            return float(self.s[-1]) if hasattr(self, "s") else 0.0
        if not self.fitted:
            w = float(self.segment_speeds[-1])
            return float(self.s[-1]) + w * (t - float(self.times[-1]))
        g = float(self._g(np.array([self.speed * (t - self.turn_time)]), self.amplitude)[0])
        return self.extreme - g

    def predict_xy(self, t: float) -> np.ndarray:
        return self.origin + self.s_at(t) * self.direction

    def velocity_dir(self, t: float) -> np.ndarray:
        """Unit xy direction the cube moves in at time t (zero vector if static)."""
        if self.static:
            return np.zeros(2)
        sign = np.sign(self.s_at(t + 0.05) - self.s_at(t - 0.05))
        return float(sign) * self.direction

    def summary(self) -> dict[str, Any]:
        return {
            "static": self.static,
            "fitted": self.fitted,
            "direction": self.direction,
            "speed_mps": self.speed,
            "amplitude_m": self.amplitude,
            "turn_time_s": self.turn_time,
            "extreme_m": self.extreme,
            "residual_m": self.residual_m,
            "n_reversals": self.n_reversals,
            "n_samples": len(self.samples),
        }


def observe_motion(
    perceive, wait, now, record=None, *, min_samples: int = 5, max_samples: int = 12, span_m: float | None = None
) -> tuple:
    """Sample a moving object until its MotionModel is pinned down.

    perceive(k) -> (xy_or_xyz_position, extra) is called from a pose where the arm does not
    block the camera; wait() advances the simulation (e.g. open_gripper() on an open gripper,
    30 control steps); now() is the sim clock (env.get_current_time_s()). Stops at
    `min_samples` if the object is static, else once a reversal lies inside the sampled window
    with one more sample after it (so the turning point is observed, not extrapolated), or at
    `max_samples`. Returns (model, samples, last_extra)."""
    samples: list = []
    last = None
    model = None
    for k in range(max_samples):
        if k > 0:
            wait()
        # The clock is read BEFORE perceiving: the image is taken at the start of the call, and
        # under a latency_* preset the perception calls themselves advance the simulation.
        t_obs = float(now())
        position, last = perceive(k)
        samples.append((t_obs, np.asarray(position, dtype=np.float64)))
        model = MotionModel(samples, span_m=span_m)
        if record is not None:
            record("motion_sample", k=k, t=samples[-1][0], position=samples[-1][1], speed=model.speed,
                   n_reversals=model.n_reversals, residual_m=model.residual_m)
        if len(samples) < min_samples:
            continue
        if model.static:
            break
        if model.n_reversals >= 1 and model.fitted and samples[0][0] <= model.turn_time <= samples[-2][0]:
            break
    if record is not None:
        record("motion_model", **model.summary())
    return model, samples, last

# Names the solvers used before these helpers were shared.
_jsonable = _plain = to_jsonable
_depth_2d = depth_2d
_safe_name = safe_name
