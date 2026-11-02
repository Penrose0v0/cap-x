"""Every hard-coded solver, as the stub server serves it (shared helpers and, for a level-up
solver, the task's base solver inlined), must be a single compilable code block that defines
main() and runs it exactly once."""

import ast
import re
from pathlib import Path

import pytest

from capx.serving.static_solver_server import load_solver_source

ROOT = Path(__file__).resolve().parents[1] / "heuristics"
SOLVERS = sorted(ROOT.glob("*/solver_s3*.py"))


@pytest.mark.parametrize("solver_path", SOLVERS, ids=[f"{p.parent.name}/{p.stem}" for p in SOLVERS])
def test_served_solver_compiles(solver_path: Path) -> None:
    source = load_solver_source(solver_path, ROOT)
    assert not re.search(r"^from heuristics\b", source, re.M)
    tree = ast.parse(source, filename=str(solver_path))
    compile(tree, str(solver_path), "exec")
    top_level_defs = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    assert "main" in top_level_defs
    # The served block must call main() exactly once at top level: a level-up solver inlines
    # its base solver, whose own main() call has to be stripped.
    main_calls = [
        node
        for node in tree.body
        if isinstance(node, (ast.Expr, ast.If))
        and "main()" in ast.unparse(node).replace(" ", "")
    ]
    assert len(main_calls) == 1, ast.unparse(main_calls[0]) if main_calls else "no main() call"
