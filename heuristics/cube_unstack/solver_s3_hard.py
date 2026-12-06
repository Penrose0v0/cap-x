"""S3 solver for ``cube_unstack`` under the ``unstack_3_cubes`` preset: a red/green/blue
tower (blue on top). Same pipeline as ``solver_s3.py``; blue comes off first, then green,
each to its own free spot, red stays."""

from __future__ import annotations

from heuristics.cube_unstack.solver_s3 import *  # noqa: F401,F403 -- inlined by static_solver_server

record = make_recorder("cube_unstack_hard", TRACE, ARTIFACT_DIR)  # noqa: F405

TOWER_TOP_DOWN = ["blue", "green"]


if __name__ == "__main__":
    main()  # noqa: F405
