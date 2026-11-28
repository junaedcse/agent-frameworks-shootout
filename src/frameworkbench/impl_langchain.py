"""LangChain core: ``bind_tools`` + a hand-written tool loop (no graph runtime)."""

from __future__ import annotations

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, ToolMessage

from frameworkbench.scripted_models import ScriptedChatModel, lc_tools
from frameworkbench.task import QUESTION, SYSTEM, Recorder, RunResult


def run() -> RunResult:
    rec = Recorder()
    tools = {t.name: t for t in lc_tools()}
    model = ScriptedChatModel(recorder=rec).bind_tools(list(tools.values()))
    messages: list[BaseMessage] = [SystemMessage(SYSTEM), HumanMessage(QUESTION)]
    called: list[str] = []
    while True:
        ai = model.invoke(messages)
        messages.append(ai)
        if not ai.tool_calls:
            return RunResult(str(ai.content), rec, called)
        for tc in ai.tool_calls:
            called.append(tc["name"])
            out = tools[tc["name"]].invoke(tc["args"])
            messages.append(ToolMessage(str(out), tool_call_id=tc["id"]))
