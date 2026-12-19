from capx.envs.tasks.base import CodeExecutionEnvBase

PROMPT = """
You are controlling a two-arm Franka Emika robot system on opposite sides of the table with API described below.
Goal: The two arms should coordinate to lift a pot. Arm 0 should grasp handle 0, and Arm 1 should grasp handle 1. Then both arms should lift the pot up at the same height.

Scene (all API poses are in robot0's base frame, meters; z is up):
- Arm 0's base is at the origin facing +x; arm 1's base is at about (1.12, 0, 0) facing -x. The table top is at z = -0.122.
- The pot starts near (0.56, 0) with a random yaw. Handle 0 is on arm 0's side (smaller x), handle 1 on arm 1's side. On the standard pot each handle is a frame whose graspable outer bar is horizontal, about 0.155 m from the pot centre and 0.13 m above the table (z about 0.01), and runs perpendicular to the pot-centre-to-handle direction.
- `get_handle0_pos()` / `get_handle1_pos()` return the centroid of the visible handle (for a frame-shaped handle, about 0.03 m closer to the pot than the outer bar, at bar height). `get_pot_pose()` returns the pot centre (x, y), the rim height (z) and the yaw. They print a WARNING when the detections look inconsistent.
- At the start the grippers hover over the pot and can hide the handles; raise both arms first, then perceive.
- `get_arm0_gripper_pose()` / `get_arm1_gripper_pose()` return the fingertip point that `goto_pose_*` positions, so sending a pose read from them straight back to `goto_pose_*` does not move the arm.
- `z_approach` backs off along the gripper's own approach (tool z) axis, not world z.
- A grasp that works: top-down on each outer bar (gripper pointing straight down) with the fingers closing along the pot-centre-to-handle direction d = (dx, dy): quaternion_wxyz = [0, cos(psi/2), sin(psi/2), 0] with psi = atan2(dx, -dy). Open both grippers, `goto_pose_both` to the two bars with z_approach of about 0.1, close both grippers, then `goto_pose_both` straight up by about 0.2 m.
- Success: the pot's bottom must end more than 0.10 m above the table. Lift both hands together to the same height so the pot stays level.
- Budget: the episode has 5000 simulation steps in total; after that the robot cannot move. Each `goto_pose_*` motion takes up to 100 steps (up to 200 with z_approach), `open_gripper_*` 40 and `close_gripper_*` 60, so a full grasp-and-lift uses about 300.
- `goto_pose_*` print a WARNING with the residual when a pose is out of reach (beyond 5 cm the arms do not move) or when an arm stops short of its target.

You may write python code comments for reasoning but ONLY write the executable Python code and do not write it in code fences.
The functions (APIs) above are already imported to the environment. If you want to use numpy, you need to import it explicitly.
"""

ORACLE_CODE = """
import numpy as np
import time
from scipy.spatial.transform import Rotation as R

# --- Get poses ---
# Handle both privileged (2 values) and non-privileged (3 values) APIs

use_privileged_api = False
if callable(globals().get("get_handle0_pose")):
    use_privileged_api = True


if not use_privileged_api:
    # Non-privileged (vision) API
    # Raise both arms out of the camera's view of the pot.
    p0, q0 = get_arm0_gripper_pose()
    p1, q1 = get_arm1_gripper_pose()
    goto_pose_both(p0 + np.array([-0.1, 0.0, 0.15]), q0, p1 + np.array([0.1, 0.0, 0.15]), q1)

    pot_pos, pot_quat = get_pot_pose()
    h0 = get_handle0_pos()
    h1 = get_handle1_pos()
    d = (h0[:2] - h1[:2]) / np.linalg.norm(h0[:2] - h1[:2])  # pot centre -> handle 0

    def top_down(direction):
        psi = np.arctan2(direction[0], -direction[1])
        return np.array([0.0, np.cos(psi / 2), np.sin(psi / 2), 0.0])

    # Outer bars: ~0.03 m beyond the handle centroids, at the same height.
    bar0 = h0 + 0.025 * np.array([d[0], d[1], 0.0])
    bar1 = h1 - 0.025 * np.array([d[0], d[1], 0.0])
    quat0 = top_down(d)
    quat1 = top_down(-d)

    open_gripper_arm0()
    open_gripper_arm1()
    goto_pose_both(bar0, quat0, bar1, quat1, z_approach=0.12)
    close_gripper_arm0()
    close_gripper_arm1()

    lift = np.array([0.0, 0.0, 0.2])
    goto_pose_both(bar0 + lift, quat0, bar1 + lift, quat1)
else:
    # Privileged API: returns (position, quaternion_wxyz)
    handle0_pos, handle0_wxyz = get_handle0_pose()
    handle1_pos, handle1_wxyz = get_handle1_pose()
    
    def get_target_gripper_pose(handle_wxyz):
        w, x, y, z = handle_wxyz
        obj_quat_scipy = [x, y, z, w]
        r_obj = R.from_quat(obj_quat_scipy)
        r_flip = R.from_euler('x', 180, degrees=True)
        
        r_gripper = r_obj * r_flip
        
        g_x, g_y, g_z, g_w = r_gripper.as_quat()
        return np.array([g_w, g_x, g_y, g_z])

    handle0_wxyz_target = get_target_gripper_pose(handle0_wxyz)
    handle1_wxyz_target = get_target_gripper_pose(handle1_wxyz)
    
    # --- Sequence ---
    
    # 1. Open grippers
    open_gripper_arm0()
    open_gripper_arm1()
    
    goto_pose_arm0(handle0_pos, handle0_wxyz_target, z_approach=0.2)
    goto_pose_arm1(handle1_pos, handle1_wxyz_target, z_approach=0.2)
    
    handle0_pos[2] -= 0.0
    handle1_pos[2] -= 0.0
    goto_pose_both(handle0_pos, handle0_wxyz_target, handle1_pos, handle1_wxyz_target)
    
    close_gripper_arm0()
    close_gripper_arm1()
    
    # 4. Lift both arms together
    lift_height = 0.20
    target_pos0 = handle0_pos.copy()
    target_pos0[2] += lift_height
    target_pos1 = handle1_pos.copy()
    target_pos1[2] += lift_height
    
    # Move arms up simultaneously
    goto_pose_both(target_pos0, handle0_wxyz_target, target_pos1, handle1_wxyz_target)
"""


# ---------------------------- High-level Env -----------------------------
class TwoArmLiftCodeEnv(CodeExecutionEnvBase):
    """High-level code environment for two-arm lift task."""

    prompt = PROMPT
    oracle_code = ORACLE_CODE


__all__ = [
    "TwoArmLiftCodeEnv",
]
