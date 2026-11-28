import json

import pytest

from frameworkbench import impl_autogen, impl_langchain, impl_langgraph, impl_plain
from frameworkbench.task import (
    EXPECTED,
    Recorder,
    RunResult,
    convert_currency,
    count_tokens,
    get_policy_limit,
)
from harness.run import loc, transitive_deps


@pytest.mark.parametrize("impl", [impl_plain, impl_langchain, impl_langgraph, impl_autogen])
def test_every_framework_solves_the_task_identically(impl) -> None:  # type: ignore[no-untyped-def]
    r = impl.run()
    assert r.correct, r.answer
    assert r.recorder.calls == 3
    assert r.recorder.tool_schema_tokens > 0 and r.recorder.message_tokens > 0


def test_tools() -> None:
    assert json.loads(get_policy_limit("Hotel", "TORONTO"))["nightly_cap"] == 200.0
    assert convert_currency(400.0, "CAD", "USD") == EXPECTED


def test_recorder_and_tokens() -> None:
    rec = Recorder()
    rec.record(["hello world"], [{"a": 1}], "sys")
    rec.record(["x"], [], "sys")
    assert rec.calls == 2 and rec.system_prompts == ["sys"]
    assert rec.prompt_tokens == rec.message_tokens + rec.tool_schema_tokens
    assert count_tokens("internationalization") == 4
    assert not RunResult("wrong", rec, []).correct


def test_harness_helpers() -> None:
    assert transitive_deps(["langchain-core"]) > 5
    assert transitive_deps([]) == 0
    assert 5 < loc("frameworkbench.impl_langgraph") < 40
