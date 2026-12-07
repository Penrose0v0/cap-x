from capx.envs.tasks.base import CodeExecutionEnvBase

PROMPT = """
You are controlling a Franka Emika robot with API described below.
Goal: The robot is already holding the red cube in its closed gripper, lifted above the table, with the gripper pointing straight down and grasping the cube about its centre. Gently put the red cube down on the table: lower it until it rests on the table, and only then open the gripper. Then move the gripper up, at least 10 cm away from the cube. Nothing should be dropped from a height.
The table top is at z = -0.122 m in the robot base frame that all poses use. Use the extent of the cube to calculate the exact height for placement.
You may write python code comments for reasoning but ONLY write the executable Python code and do not write it in code fences.
The functions (APIs) below are already imported to the environment. If you want to use numpy, you need to import it explicitly.
"""

ORACLE_CODE = """
import numpy as np

TABLE_Z = -0.122
down = np.array([0.0, 0.0, 1.0, 0.0])  # gripper pointing down (wxyz)

# Where the held cube is; the gripper holds it about its centre
cube_pos, _, cube_ext = get_object_pose("red cube", return_bbox_extent=True)

# Lower the cube until its bottom face touches the table (extent is the full side length)
place_pos = cube_pos.copy()
place_pos[2] = TABLE_Z + cube_ext[2] / 2 - 0.002
goto_pose(place_pos, down, z_approach=0.03)
open_gripper()

# Move the hand straight up, away from the cube
retract = place_pos.copy()
retract[2] += 0.12
goto_pose(retract, down)
"""


class FrankaPutdownCodeEnv(CodeExecutionEnvBase):
    """High-level code environment for cube_putdown (reverse of cube_lifting)."""

    prompt = PROMPT
    oracle_code = ORACLE_CODE


__all__ = ["FrankaPutdownCodeEnv"]
