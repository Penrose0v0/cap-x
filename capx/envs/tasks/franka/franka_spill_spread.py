from capx.envs.tasks.base import CodeExecutionEnvBase

# spill_spread: the reverse of spill_wipe (capx/envs/simulators/robosuite_spill_spread_variants.py).
# Same calibration as spill_wipe's prompt: with the sponge's TCP offset, a downward pad
# commanded at z = 0.0 rests flat on the table (the table top is ~2 cm below that frame's
# z = 0, which is exactly where the pad underside ends up).
PROMPT = """
You are controlling a Franka Emika robot with API described below.
Goal: spread the brown stain over the whole 'yellow marked region' on the table with the sponge.
A sponge is already attached to your gripper/end-effector. The stain appears wherever the sponge is pressed onto the yellow marked region; cover all of the region.
Stay inside the yellow marked region: do not press the sponge onto the table outside it, and do not ram it into the table.
When you are done, lift the sponge off the table.
The table surface height is exactly z = 0.0 m, and pressing should be performed at that height (no extra offset).
Use the region extents to inform the min/max x and y bounds of the pressing motions. The sponge is 0.12 m long along y and about 0.06 m wide along x.
Avoid large motions since large deltas between inverse kinematics solutions may not guarantee optimal trajectories.
Use a downward-facing orientation (0,0,1,0 wxyz) for the sponge.
You may write python code comments for reasoning but ONLY write the executable Python code and do not write it in code fences.
The functions (APIs) below are already imported to the environment. If you want to use numpy, you need to import it explicitly.
"""

ORACLE_CODE = """
import numpy as np

region_pos, _, region_extent = get_object_pose("yellow marked region", return_bbox_extent=True)
down_quat = np.array([0.0, 0.0, 1.0, 0.0])

center_x, center_y, _ = region_pos
extent_x, extent_y, _ = region_extent

# Keep the whole sponge (0.12 m along y, ~0.06 m along x) inside the region.
half_pad_x, half_pad_y = 0.035, 0.065
min_x, max_x = center_x - extent_x / 2.0 + half_pad_x, center_x + extent_x / 2.0 - half_pad_x
min_y, max_y = center_y - extent_y / 2.0 + half_pad_y, center_y + extent_y / 2.0 - half_pad_y

x_positions = np.linspace(min_x, max_x, max(2, int(np.ceil((max_x - min_x) / 0.03)) + 1))
y_positions = np.linspace(min_y, max_y, max(2, int(np.ceil((max_y - min_y) / 0.08)) + 1))

z_press = 0.0
z_approach = 0.08

for i, y in enumerate(y_positions):
    x_traj = x_positions if i % 2 == 0 else x_positions[::-1]
    # Put the sponge down inside the region, from above.
    goto_pose(np.array([x_traj[0], y, z_approach]), down_quat)
    for _ in range(3):
        goto_pose(np.array([x_traj[0], y, z_press]), down_quat)
    for x in x_traj[1:]:
        goto_pose(np.array([x, y, z_press]), down_quat)
    goto_pose(np.array([x_traj[-1], y, z_approach]), down_quat)

# Lift the sponge off the table at the end.
goto_pose(np.array([center_x, center_y, 0.15]), down_quat)
"""


class FrankaSpillSpreadCodeEnv(CodeExecutionEnvBase):
    """High-level code environment for Franka spill spread (reverse of spill wipe)."""

    prompt = PROMPT
    oracle_code = ORACLE_CODE


__all__ = [
    "FrankaSpillSpreadCodeEnv",
]
