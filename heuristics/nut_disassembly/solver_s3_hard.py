"""S3 solver for ``nut_disassembly`` under the ``both_nuts`` level-up preset: the square nut
starts on the square peg (y = +0.10) and the round nut on the round peg (y = -0.10). Same
pipeline as ``solver_s3.py``, run for the square pair and then the round pair; each nut is put
down 17 cm in front of its own peg, so the two end up 20 cm apart.

The round nut is a ring of eight bars (outer corners 5.8 cm from the centre) with the same
handle bar 6 mm further out (tip at 8.5 cm), so its handle-tip band starts at 6.2 cm.
"""

from __future__ import annotations

import numpy as np
from heuristics.nut_disassembly.solver_s3 import *  # noqa: F401,F403 -- inlined by static_solver_server

ROUND_SEATED = DisassemblySpec(  # noqa: F405
    name="round",
    peg_x_range=SQUARE_SEATED.peg_x_range,  # noqa: F405
    peg_y_range=(-SQUARE_SEATED.peg_y_range[1], -SQUARE_SEATED.peg_y_range[0]),  # noqa: F405
    handle_center_offset=0.060,
    grasp_offset=0.070,
    tip_radius_range=(0.062, 0.095),
    tip_to_grasp=0.004,
    place_offset_xy=(-0.17, 0.0),
    artifact_prefix="round_",
)

record = make_recorder("nut_disassembly_hard", TRACE, ARTIFACT_DIR)  # noqa: F405


def main() -> None:
    global RESULT

    np.random.seed(0)
    specs = (SQUARE_SEATED, ROUND_SEATED)  # noqa: F405
    record("pipeline_start", mode="S3", llm_calls=0, nuts=[spec.name for spec in specs])
    results = {}
    table_height = None
    for spec in specs:
        results[spec.name] = disassemble(spec, table_height)  # noqa: F405
        # The first put-down nut and the arm do not change the table plane; reuse it.
        table_height = float(results[spec.name]["table_height"])
    RESULT = _jsonable({"mode": "S3", "llm_calls": 0, "nuts": results})  # noqa: F405
    record("pipeline_complete", result=RESULT)


if __name__ == "__main__":
    main()
