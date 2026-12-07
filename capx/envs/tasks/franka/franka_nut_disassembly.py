from capx.envs.tasks.base import CodeExecutionEnvBase

PROMPT = """
You are controlling a Franka Emika robot with API described below.
Goal: The `brown square nut` is seated on the `square peg`: the peg sticks up through the nut's hole and the nut rests on the table around it. Take the brown square nut off the square peg: grasp it, lift it straight up until it is clear above the top of the peg, then gently put it down flat on the table at least 15 cm away from the peg, open the gripper and move the gripper away from the nut. Nothing should be dropped from a height.
Note that you would grasp the nut by its handle. You can try language query `extruded handle of the brown square nut` to get a good grasp at the handle.
The brown square nut and the extruded handle of the brown square nut are part of the same rigid body.
The grasp pose query for 'extruded handle of the brown square nut' returns an end-effector pose expressed in world frame, located on the handle region.
You may write python code comments for reasoning but ONLY write the executable Python code and do not write it in code fences.
The functions (APIs) below are already imported to the environment.
If you want to use numpy, or scipy for spatial transformations, you need to import it explicitly.
"""

ORACLE_CODE = """
import numpy as np

# 1. Grasp the nut by its handle (approach from above)
handle_pos, handle_quat = sample_grasp_pose("extruded handle of the brown square nut")
peg_pos, _, peg_ext = get_object_pose("square peg", return_bbox_extent=True)
goto_pose(handle_pos, handle_quat, z_approach=0.05)
close_gripper()

# 2. Lift straight up until the nut clears the top of the peg (extent is the full size)
lift = handle_pos.copy()
lift[2] = peg_pos[2] + peg_ext[2] / 2 + 0.08
goto_pose(lift, handle_quat)

# 3. Carry it 18 cm towards the robot and lower it to the height it was grasped at
place = handle_pos.copy()
place[0] -= 0.18
place[2] = handle_pos[2] + 0.003
above = place.copy()
above[2] = lift[2]
goto_pose(above, handle_quat)
goto_pose(place, handle_quat)
open_gripper()

# 4. Move the gripper away
retract = place.copy()
retract[2] += 0.12
goto_pose(retract, handle_quat)
"""


class FrankaNutDisassemblyCodeEnv(CodeExecutionEnvBase):
    """High-level code environment for nut_disassembly (reverse of nut_assembly)."""

    prompt = PROMPT
    oracle_code = ORACLE_CODE


__all__ = ["FrankaNutDisassemblyCodeEnv"]
