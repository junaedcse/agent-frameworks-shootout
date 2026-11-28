"""LangGraph: the prebuilt ReAct agent (``create_react_agent``)."""

from __future__ import annotations

import warnings

from langgraph.prebuilt import create_react_agent

from frameworkbench.scripted_models import ScriptedChatModel, lc_tools
from frameworkbench.task import QUESTION, SYSTEM, Recorder, RunResult


def run() -> RunResult:
    rec = Recorder()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        agent = create_react_agent(ScriptedChatModel(recorder=rec), lc_tools(), prompt=SYSTEM)
    out = agent.invoke({"messages": [("user", QUESTION)]})
    called = [tc["name"] for m in out["messages"] for tc in getattr(m, "tool_calls", [])]
    return RunResult(str(out["messages"][-1].content), rec, called)
