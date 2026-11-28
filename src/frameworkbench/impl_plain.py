"""Plain Python: an explicit loop over an OpenAI-style message list."""

from __future__ import annotations

import inspect
import json
from typing import Any

from frameworkbench.task import PLAN, QUESTION, SYSTEM, TOOLS, Recorder, RunResult


def _schema(fn: Any) -> dict[str, Any]:
    params = {
        n: {"type": "number" if p.annotation in ("float", float) else "string"}
        for n, p in inspect.signature(fn).parameters.items()
    }
    return {
        "type": "function",
        "function": {
            "name": fn.__name__,
            "description": inspect.getdoc(fn),
            "parameters": {"type": "object", "properties": params, "required": list(params)},
        },
    }


SCHEMAS = [_schema(f) for f in TOOLS.values()]


def run() -> RunResult:
    rec = Recorder()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": QUESTION},
    ]
    called: list[str] = []
    for step in PLAN:
        rec.record([json.dumps(m) for m in messages], SCHEMAS, SYSTEM)
        if isinstance(step, str):
            return RunResult(step, rec, called)
        for name, args in step:
            called.append(name)
            messages.append({"role": "assistant", "tool_call": {"name": name, "args": args}})
            messages.append({"role": "tool", "name": name, "content": TOOLS[name](**args)})
    raise RuntimeError("plan ended without an answer")
