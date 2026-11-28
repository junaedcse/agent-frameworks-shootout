"""Framework-tax benchmark.

    python -m harness.run [--out results] [--runs 200]

Same task, same tools, same scripted model. Measures what each framework adds:
prompt tokens on the wire, model calls, orchestration latency, cold-import time,
transitive dependencies and implementation size.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata as md
import json
import logging
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from frameworkbench.task import RunResult
from harness.plots import bars, grouped_bars

IMPLS = {
    "plain_python": ("frameworkbench.impl_plain", "frameworkbench.task", []),
    "langchain_core": (
        "frameworkbench.impl_langchain",
        "langchain_core.language_models",
        ["langchain-core"],
    ),
    "langgraph": (
        "frameworkbench.impl_langgraph",
        "langgraph.prebuilt",
        ["langgraph", "langchain-core"],
    ),
    "autogen_agentchat": (
        "frameworkbench.impl_autogen",
        "autogen_agentchat.agents",
        ["autogen-agentchat", "autogen-ext"],
    ),
}
NOT_MEASURED = {
    "crewai": "native dependency google-re2 failed to build on the benchmark machine",
    "llama_index": "native dependency greenlet failed to build on the benchmark machine",
}


def transitive_deps(roots: list[str]) -> int:
    seen: set[str] = set()
    stack = list(roots)
    while stack:
        name = re.split(r"[\s;<>=!~\[]", stack.pop(), maxsplit=1)[0].lower().replace("_", "-")
        if not name or name in seen:
            continue
        try:
            reqs = md.requires(name) or []
        except md.PackageNotFoundError:
            continue
        seen.add(name)
        stack += [r for r in reqs if "extra ==" not in r]
    return len(seen)


def cold_import_ms(module: str, repeats: int = 5) -> float:
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        subprocess.run([sys.executable, "-W", "ignore", "-c", f"import {module}"], check=True)
        times.append((time.perf_counter() - t0) * 1000)
    base = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        subprocess.run([sys.executable, "-c", "pass"], check=True)
        base.append((time.perf_counter() - t0) * 1000)
    return round(statistics.median(times) - statistics.median(base), 1)


def loc(module: str) -> int:
    path = Path(importlib.import_module(module).__file__ or "")
    body = path.read_text().split('"""', 2)[-1]
    return sum(1 for ln in body.splitlines() if ln.strip() and not ln.strip().startswith("#"))


def main() -> None:
    logging.getLogger("autogen_ext").setLevel(logging.ERROR)
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--runs", type=int, default=200)
    args = ap.parse_args()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)

    table: dict[str, Any] = {}
    for name, (impl, import_target, roots) in IMPLS.items():
        run = importlib.import_module(impl).run
        first: RunResult = run()
        lat = []
        for _ in range(args.runs):
            t0 = time.perf_counter()
            r: RunResult = run()
            lat.append((time.perf_counter() - t0) * 1000)
            assert r.correct
        q = statistics.quantiles(lat, n=20)
        table[name] = {
            "correct": first.correct,
            "model_calls": first.recorder.calls,
            "prompt_tokens": first.recorder.prompt_tokens,
            "message_tokens": first.recorder.message_tokens,
            "tool_schema_tokens": first.recorder.tool_schema_tokens,
            "overhead_ms_p50": round(statistics.median(lat), 3),
            "overhead_ms_p95": round(q[-1], 3),
            "cold_import_ms": cold_import_ms(import_target),
            "transitive_dependencies": transitive_deps(roots),
            "implementation_loc": loc(impl),
        }
    base = table["plain_python"]["prompt_tokens"]
    for m in table.values():
        m["token_overhead_vs_plain"] = round(m["prompt_tokens"] / base - 1, 3)
    table["not_measured"] = NOT_MEASURED
    (out / "metrics.json").write_text(json.dumps(table, indent=2) + "\n")

    names = list(IMPLS)
    grouped_bars(
        {
            n: {
                "message tokens": table[n]["message_tokens"],
                "tool-schema tokens": table[n]["tool_schema_tokens"],
            }
            for n in names
        },
        ["message tokens", "tool-schema tokens"],
        "Prompt tokens sent per task (same task, same model script)",
        out / "tokens.png",
        ylabel="tokens",
        ylim=None,
    )
    bars(
        {n: table[n]["overhead_ms_p50"] for n in names},
        "Orchestration overhead per task (p50, ms)",
        out / "latency.png",
        "ms",
        highlight_last=False,
    )
    bars(
        {n: table[n]["cold_import_ms"] for n in names},
        "Cold import time (ms)",
        out / "import.png",
        "ms",
        highlight_last=False,
    )

    print(
        f"{'impl':<20}{'calls':>6}{'tokens':>8}{'+%':>7}{'p50ms':>8}"
        f"{'import':>8}{'deps':>6}{'loc':>5}"
    )
    for n in names:
        m = table[n]
        print(
            f"{n:<20}{m['model_calls']:>6}{m['prompt_tokens']:>8}"
            f"{m['token_overhead_vs_plain'] * 100:>6.1f}%{m['overhead_ms_p50']:>8.2f}"
            f"{m['cold_import_ms']:>8.0f}{m['transitive_dependencies']:>6}"
            f"{m['implementation_loc']:>5}"
        )


if __name__ == "__main__":
    main()
