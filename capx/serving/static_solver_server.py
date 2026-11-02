"""Stub HTTP server that returns a pre-written solver as if it were an LLM answer.

Wire this into the sweep pipeline exactly like ``claude_code_server.py``: the
sweep points its ``server_url`` here, and every ``POST /chat/completions``
returns the contents of ``heuristics/<task>/solver_s3.py`` wrapped in a
```python fence -- capx's ``_extract_code()`` then pulls that out and hands it
to ``_exec_user_code`` as if a model had written it.

Task dispatch is by ``request.model``: convention is ``heuristic/<task_short>``
(e.g. ``heuristic/cube_restack``), so callers just set ``MODEL`` per worker.
``heuristic/<task_short>_<suffix>`` serves the task's alternative solver
``heuristics/<task_short>/solver_s3_<suffix>.py`` (e.g. ``heuristic/cube_stack_hard`` ->
``heuristics/cube_stack/solver_s3_hard.py``, the solver written for the task's level-up
preset). No auth, no state -- the files on disk are the whole "policy".
"""

from __future__ import annotations

import itertools
import re
import time
from pathlib import Path
from typing import Literal

import tyro
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel


_id_counter = itertools.count()


class ImageUrl(BaseModel):
    url: str


class ContentItem(BaseModel):
    type: Literal["text", "image_url"]
    text: str | None = None
    image_url: ImageUrl | None = None


class Message(BaseModel):
    role: str
    content: str | list[ContentItem] | None = None


class ChatCompletionRequest(BaseModel):
    model: str = "heuristic/cube_restack"
    messages: list[Message]
    temperature: float | None = None
    max_tokens: int | None = None
    stream: bool = False


class ChatCompletionResponseChoice(BaseModel):
    index: int
    message: Message
    finish_reason: str | None = None


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list[ChatCompletionResponseChoice]


def _resolve_solver_path(model: str, model_prefix: str, solver_root: Path) -> Path:
    if not model.startswith(model_prefix):
        raise HTTPException(
            status_code=400,
            detail=f"model must start with '{model_prefix}', got '{model}'",
        )
    name = model[len(model_prefix):]
    candidates = [solver_root / name / "solver_s3.py"]
    if "_" in name:
        # "<task>_<suffix>" -> heuristics/<task>/solver_s3_<suffix>.py (see module docstring).
        task, suffix = name.rsplit("_", 1)
        candidates.append(solver_root / task / f"solver_s3_{suffix}.py")
    for path in candidates:
        if path.exists():
            return path
    raise HTTPException(
        status_code=404,
        detail=f"no solver for '{name}': tried {', '.join(str(p) for p in candidates)}",
    )


_STAR_IMPORT = re.compile(r"^from (heuristics(?:\.\w+)*) import \*.*$", re.M)
_MAIN_GUARD = re.compile(r"^if __name__ == [\"']__main__[\"']:\n(?:[ \t]+.*\n?|\n)*", re.M)


def _inline_module(module: str, solver_root: Path, seen: set[str]) -> str:
    """Source of ``heuristics.<...>`` with its own star-imports inlined in turn. Each module
    is inlined once (a later import of the same module becomes a comment), its
    ``from __future__`` lines are dropped (they would no longer be at the top of the file),
    and its ``if __name__ == "__main__":`` block is removed so only the outermost file's
    runs."""
    if module in seen:
        return f"# ({module} already inlined above)"
    seen.add(module)
    rel = Path(*module.split(".")[1:])
    path = solver_root / rel.with_suffix(".py")
    body = path.read_text(encoding="utf-8")
    body = "\n".join(line for line in body.splitlines() if not line.startswith("from __future__"))
    body = _MAIN_GUARD.sub("", body)
    body = _STAR_IMPORT.sub(lambda m: _inline_module(m.group(1), solver_root, seen), body)
    return f"# --- heuristics/{rel}.py (inlined) ---\n{body}\n# --- end {rel} ---"


def load_solver_source(solver_path: Path, solver_root: Path) -> str:
    """The solver file with every ``from heuristics.<module> import *`` replaced by that
    module's source (recursively), so the sandbox receives one self-contained block: the
    sandbox has no ``heuristics`` package on its path, and a served policy should read as a
    single submission. ``heuristics.common`` is the shared-helpers case; a level-up solver
    (``solver_s3_hard.py``) imports its task's ``solver_s3`` the same way and overrides or
    reuses its functions."""
    source = solver_path.read_text(encoding="utf-8")
    seen: set[str] = set()
    return _STAR_IMPORT.sub(lambda m: _inline_module(m.group(1), solver_root, seen), source)


def create_app(solver_root: Path, model_prefix: str) -> FastAPI:
    app = FastAPI(title="Static Solver Stub", version="1.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.post("/chat/completions")
    async def chat_completions(request: ChatCompletionRequest):
        if request.stream:
            raise HTTPException(status_code=400, detail="streaming not supported")

        solver_path = _resolve_solver_path(request.model, model_prefix, solver_root)
        # Re-read on every request so the file is hot-swappable without restart.
        solver_src = load_solver_source(solver_path, solver_root)
        content = f"```python\n{solver_src}\n```\n"

        return ChatCompletionResponse(
            id=f"static-solver-{next(_id_counter)}",
            created=int(time.time()),
            model=request.model,
            choices=[
                ChatCompletionResponseChoice(
                    index=0,
                    message=Message(role="assistant", content=content),
                    finish_reason="stop",
                )
            ],
        )

    @app.get("/health")
    async def health():
        return {"status": "ok", "solver_root": str(solver_root)}

    return app


def main(
    solver_root: str = "heuristics",
    host: str = "127.0.0.1",
    port: int = 8118,
    model_prefix: str = "heuristic/",
):
    """Start the static-solver stub.

    Requests are matched by ``model = "<model_prefix><task>"`` (default prefix
    ``heuristic/``) and served from ``<solver_root>/<task>/solver_s3.py``. The
    file is re-read on every request so you can edit a solver mid-sweep.
    """
    root = Path(solver_root).resolve()
    if not root.is_dir():
        raise SystemExit(f"solver_root does not exist: {root}")
    app = create_app(solver_root=root, model_prefix=model_prefix)
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    tyro.cli(main)
