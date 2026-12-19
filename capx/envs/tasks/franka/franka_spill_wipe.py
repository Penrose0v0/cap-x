from capx.envs.tasks.base import CodeExecutionEnvBase

# Measured in the robot base frame (the frame both API functions use): the table top is at
# z = -0.022 m and, with the sponge facing down, the wiping face sits 0.022 m below the commanded
# tool point, so z = 0.0 just touches and z = -0.005 presses ~2 mm (flat; a dirt marker only
# counts as wiped when the face is at or below its centre). The target is called 'dirt', not
# "brown spill": colour tints make "brown" wrong, and bare "spill" makes SAM3 pick floor blobs.
# Budget: Wipe's horizon is 4000 control steps and each goto_pose runs <= 10 of them.
PROMPT = """
You are controlling a Franka Emika robot with API described below.
Goal: wipe all of the 'dirt' (small spots on the table top) off the table.
A sponge is already attached to your gripper/end-effector; use a downward-facing orientation (0,0,1,0 wxyz) for wiping.
Locate it with get_object_pose("dirt", return_bbox_extent=True) and use its extents, plus a margin of about 0.03 m, as the min/max x and y bounds of the wiping motions.
Wiped spots disappear. To check what is left, move the sponge clear of the table first (e.g. to (0.3, 0.0, 0.15)) and call get_object_pose("dirt") again; it raises ValueError when no dirt is visible on the table.
All positions are in the robot base frame (+z up). The table top is at z = -0.022 m. goto_pose positions the sponge's tool point, which is 0.022 m above the sponge's wiping face: command z = -0.005 m while wiping (face pressed ~2 mm into the table). At z = 0.0 the face only just touches the table and misses spots, above that it wipes nothing, and below z = -0.01 it tilts and wipes less. Travel between strokes at about z = 0.05 m.
The sponge's face is 0.12 m long along y and about 0.06 m wide along x: wipe in strokes along x, with strokes at most 0.06 m apart in y, so that every spot passes under the pressed sponge.
Each goto_pose call runs at most 10 control steps and the arm covers only ~80% of a move per call, so space waypoints along a stroke at most 0.03 m apart. The whole episode is 4000 control steps (~400 goto_pose calls); after that every motion raises an error.
Avoid large wiping motions since large deltas between inverse kinematics solutions may not guarantee optimal trajectories.
You may write python code comments for reasoning but ONLY write the executable Python code and do not write it in code fences.
The functions (APIs) below are already imported to the environment. If you want to use numpy, you need to import it explicitly.
"""

ORACLE_CODE = """
import numpy as np

dirt_pos, _, dirt_extent = get_object_pose("dirt", return_bbox_extent=True)
down_quat = np.array([0.0, 0.0, 1.0, 0.0])

margin = 0.03
min_x = dirt_pos[0] - dirt_extent[0] / 2.0 - margin
max_x = dirt_pos[0] + dirt_extent[0] / 2.0 + margin
min_y = dirt_pos[1] - dirt_extent[1] / 2.0 - margin
max_y = dirt_pos[1] + dirt_extent[1] / 2.0 + margin

# Strokes along x (waypoints <= 0.03 m apart), <= 0.06 m apart in y.
x_positions = np.linspace(min_x, max_x, max(2, int(np.ceil((max_x - min_x) / 0.03)) + 1))
y_positions = np.linspace(min_y, max_y, max(2, int(np.ceil((max_y - min_y) / 0.06)) + 1))

z_wipe = -0.005    # sponge face pressed ~2 mm into the table top (z = -0.022)
z_travel = 0.05

goto_pose(np.array([x_positions[0], y_positions[0], z_wipe]), down_quat, z_approach=z_travel - z_wipe)
for i, y in enumerate(y_positions):
    x_traj = x_positions if i % 2 == 0 else x_positions[::-1]
    for x in x_traj:
        goto_pose(np.array([x, y, z_wipe]), down_quat)
goto_pose(np.array([x_traj[-1], y_positions[-1], z_travel]), down_quat)
"""


# ---------------------------- High-level Env -----------------------------
class FrankaSpillWipeCodeEnv(CodeExecutionEnvBase):
    """High-level code environment for Franka spill wipe using SimpleExecutor."""

    prompt = PROMPT
    oracle_code = ORACLE_CODE


__all__ = [
    "FrankaSpillWipeCodeEnv",
]
