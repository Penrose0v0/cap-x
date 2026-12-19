from capx.envs.tasks.base import CodeExecutionEnvBase

# PROMPT = """
# You are controlling a Franka Emika robot with API described below.
# Goal: grasp and insert the `square nut` with its handle onto the small `square peg`.
# Note that you would grasp the nut by its handle, not the center of the nut.
# There's a rigid transform that you need to compute, and you would need to reapply the rigid transform when inserting the nut onto the peg.
# You may write python code comments for reasoning but ONLY write the executable Python code and do not write it in code fences.
# The functions (APIs) below are already imported to the environment.
# If you want to use numpy, or scipy for spatial transformations, you need to import it explicitly.
# """

# allowing code fences
PROMPT = """
You are controlling a Franka Emika robot with API described below.
Goal: grasp and insert the `brown square nut` onto the `square peg`.
Note that you would grasp the nut by its handle. You can try language query `rectangular handle of the brown square nut` to get a good grasp at the handle.
The brown square nut and the rectangular handle of the brown square nut are part of the same rigid body.
The grasp pose query for 'rectangular handle of the brown square nut' returns an end-effector pose expressed in the robot base frame, located on the handle region.
The nut's center obtained via get_object_pose('hole in the brown square nut') and the handle grasp pose obtained via 'rectangular handle of the brown square nut' have a fixed rigid transform, which must be applied correctly when inserting the nut onto the peg. Measure it while the nut is still lying on the table: once the nut is lifted these queries no longer see it reliably.
Scene geometry (all positions are in the robot base frame, metres):
- The nut is a flat square ring with a hole of about 4.5 cm; its handle centre is about 5.4 cm from the hole centre, so a handle grasp much farther than that from the hole centre is on the wrong object.
- The `square peg` is a tall square post about 3.2 cm wide whose top is about 13 cm above the table; locate it with get_object_pose('brown square pillar'). There is also a grey round peg on the table, which is not the target. The nut is inserted when the peg goes through its hole and the nut rests low on the peg, so the nut must be carried above the peg top, aligned over it (the hole leaves only about 6 mm of clearance on each side), then lowered and released.
- The peg stands near the edge of the arm's reach (about 0.8 m in front of the robot base). With the nut held by its handle, the gripper sits about 5.4 cm from the hole centre, so over the peg the handle must point back toward the robot (gripper x below about 0.78 m) or the pose is out of reach; goto_pose prints a WARNING with the distance when it cannot reach the requested pose.
- Detections print a score; a score below 0.10 means the detection may be the wrong object, so check positions against the geometry above.
- The episode has a fixed budget of about 900 simulation steps shared by all your code; one goto_pose typically uses 50-150 steps and gripper open/close about 30 each, so plan for a few deliberate motions rather than many retries. The feedback after each run reports the steps used.
You may write python code comments for reasoning but ONLY write the executable Python code and do not write it in code fences.
The functions (APIs) below are already imported to the environment.
If you want to use numpy, or scipy for spatial transformations, you need to import it explicitly.
"""
ORACLE_CODE = """
import numpy as np
from scipy.spatial.transform import Rotation as R

def pose_to_matrix(pos, quat):
    rot = R.from_quat([quat[1], quat[2], quat[3], quat[0]])  # scipy expects xyzw
    mat = np.eye(4)
    mat[:3, :3] = rot.as_matrix()
    mat[:3, 3] = pos
    return mat

def matrix_to_pose(mat):
    pos = mat[:3, 3]
    rot = R.from_matrix(mat[:3, :3])
    quat_xyzw = rot.as_quat()
    quat_wxyz = np.array([quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]])
    return pos, quat_wxyz

def flip_xy_axis(mat: np.ndarray) -> np.ndarray:
    # mat is a 3x3 rotation matrix
    flip_mat = np.array(
        [[-1, 0, 0],
         [0, -1, 0],
         [0, 0, 1]]
    )
    return mat @ flip_mat

# 1. Sample grasp pose for nut (handle)
handle_pos, handle_quat = sample_grasp_pose("extruded handle of the brown square nut")

# 2. Get poses of nut (center) and peg
nut_pos, _ = get_object_pose("white hollow center of the brown square nut")
peg_pos, peg_quat = get_object_pose("square block")

# 4. Compute transform from handle to nut center
v_world = nut_pos - handle_pos
handle_orientation = R.from_quat([handle_quat[1], handle_quat[2], handle_quat[3], handle_quat[0]]).as_matrix()
print("direction of handle: ", v_world @ handle_orientation[:, 0])
if v_world @ handle_orientation[:, 0] < 0:
    print("flipping the xy axis")
    # flip the xy axis 
    handle_orientation = flip_xy_axis(handle_orientation)
    handle_xyzw = R.from_matrix(handle_orientation).as_quat()
    handle_quat = np.array([handle_xyzw[3], handle_xyzw[0], handle_xyzw[1], handle_xyzw[2]])
else:
    print("x axis direction is correct")

# 3. Execute motion: open gripper, go to grasp pose, close, then insert
goto_pose(handle_pos, handle_quat, z_approach=0.05)  # approach from above
close_gripper()

# 3.5. Return to home joint position so that it can have a better ik solve
goto_home_joint_position()

T_handle = pose_to_matrix(handle_pos, handle_quat)
T_nut = pose_to_matrix(nut_pos, handle_quat)
T_handle_to_center = np.linalg.inv(T_nut) @ T_handle

# 5. Compute desired handle pose for insertion onto peg
T_peg = pose_to_matrix(peg_pos, peg_quat)
T_desired_handle = T_peg @ T_handle_to_center
desired_handle_pos, desired_handle_quat = matrix_to_pose(T_desired_handle)

# 6. Final insertion: move slightly along z to ensure contact
goto_pose(desired_handle_pos, desired_handle_quat, z_approach=0.05)  # approach to pe
final_pos = desired_handle_pos + np.array([0, 0, -0.02])  # lower 2 cm
goto_pose(final_pos, desired_handle_quat, z_approach=0.0)  # final insertion

# 7. Release nut if needed
open_gripper()
"""


# ---------------------------- High-level Env -----------------------------
class FrankaNutAssemblyCodeEnv(CodeExecutionEnvBase):
    """High-level code environment for Franka nut assembly using SimpleExecutor."""

    prompt = PROMPT
    oracle_code = ORACLE_CODE


__all__ = [
    "FrankaNutAssemblyCodeEnv",
]
