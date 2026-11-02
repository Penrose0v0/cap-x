"""Deterministic S3 solver for ``nut_assembly`` under the ``both_nuts`` level-up preset.

both_nuts is upstream NutAssembly's single_object_mode=0: the square nut and the round nut
both spawn (y > 0 and y < 0 of the source region) and each has to end up on its own peg
(square peg at y = +0.10, round peg at y = -0.10). The base solver (solver_s3.py, inlined by
the stub server) handles one nut/peg pair described by a NutSpec; this file runs it for the
square pair and then for the round pair. The round nut is a ring of eight bars (outer
radius 0.054 m, hole radius 0.031 m) with the same handle bar as the square nut, 6 mm
further out; its peg is a 2 cm radius cylinder, so any insertion yaw fits and the base
solver's square-symmetric yaw choice is just one of them.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from heuristics.common import *  # noqa: F401,F403 -- inlined by static_solver_server
from heuristics.nut_assembly.solver_s3 import *  # noqa: F401,F403 -- inlined by static_solver_server


# The round nut's sampler mirrors the square nut's in y ([-0.225, -0.11] vs [0.11, 0.225]
# around the table centre) and its peg mirrors the square peg (y = -0.10 vs +0.10).
ROUND_NUT = NutSpec(
    name="round",
    source_x_range=SOURCE_X_RANGE_M,
    source_y_range=(-SOURCE_Y_RANGE_M[1], -SOURCE_Y_RANGE_M[0]),
    peg_x_range=PEG_X_RANGE_M,
    peg_y_range=(-PEG_Y_RANGE_M[1], -PEG_Y_RANGE_M[0]),
    handle_center_offset=0.060,
    handle_x_range=(0.033, 0.088),
    handle_half_width=NUT_HANDLE_HALF_WIDTH_M,
    # Silhouette spans -0.0537 (ring) .. +0.0853 (handle tip) along +X.
    obb_center_offset=0.0158,
    artifact_prefix="round_",
)

record = make_recorder("nut_assembly_hard", TRACE, ARTIFACT_DIR)


def main() -> None:
    global RESULT

    np.random.seed(0)
    specs = (SQUARE_NUT, ROUND_NUT)
    record("pipeline_start", mode="S3", llm_calls=0, nuts=[spec.name for spec in specs])
    results: dict[str, Any] = {}
    for spec in specs:
        results[spec.name] = insert_nut(spec)
    RESULT = _jsonable(
        {
            "mode": results[specs[0].name]["mode"],
            "llm_calls": 0,
            "segmentation": "task_known_rgbd_roi",
            "nuts": results,
        }
    )
    record("pipeline_complete", result=RESULT)


if __name__ == "__main__":
    main()
