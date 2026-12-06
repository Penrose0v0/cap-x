from capx.envs.tasks.base import CodeExecutionEnvBase

PROMPT = """
You are controlling a Franka Emika robot with API described below.
Goal: The green cube is stacked on top of the red cube. Take the green cube off the red cube and gently put it down on the table, clear of the red cube, then open the gripper. Leave the red cube where it is. Nothing should be dropped from a height.
Use the extent of the cubes to calculate the exact height for placement.
You may write python code comments for reasoning but ONLY write the executable Python code and do not write it in code fences.
The functions (APIs) below are already imported to the environment. If you want to use numpy, scipy, torch, etc. you need to import them explicitly.
"""

ORACLE_CODE = """
import numpy as np

red_pos, _, red_ext = get_object_pose("red cube", return_bbox_extent=True)
_, _, green_ext = get_object_pose("green cube", return_bbox_extent=True)

# Pick the green cube off the top of the stack
pick_pos, pick_quat = sample_grasp_pose("green cube")
goto_pose(pick_pos, pick_quat, z_approach=0.1)
close_gripper()
lift_pos = pick_pos.copy()
lift_pos[2] += 0.1
goto_pose(lift_pos, pick_quat)

# Put it on the table 15 cm in front of the red cube (towards the robot)
place_pos = red_pos.copy()
place_pos[0] -= 0.15
# get_object_pose's extent is the full side length (FrankaControlApi.get_object_pose docstring)
place_pos[2] = red_pos[2] - red_ext[2] / 2 + green_ext[2] / 2 + 0.002
goto_pose(place_pos, pick_quat, z_approach=0.1)
open_gripper()

retract = place_pos.copy()
retract[2] += 0.1
goto_pose(retract, pick_quat)
"""


class FrankaUnstackCodeEnv(CodeExecutionEnvBase):
    """High-level code environment for cube_unstack (reverse of cube_stack)."""

    prompt = PROMPT
    oracle_code = ORACLE_CODE


__all__ = ["FrankaUnstackCodeEnv"]
