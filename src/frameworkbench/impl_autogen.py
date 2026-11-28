"""AutoGen AgentChat: ``AssistantAgent`` with tool iterations."""

from __future__ import annotations

import asyncio
import logging

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.messages import ToolCallRequestEvent

from frameworkbench.scripted_models import RecordingReplayClient
from frameworkbench.task import QUESTION, SYSTEM, TOOLS, Recorder, RunResult

logging.getLogger("autogen_ext").setLevel(logging.ERROR)  # replay client token-count noise


async def _run() -> RunResult:
    rec = Recorder()
    agent = AssistantAgent(
        "expenses",
        model_client=RecordingReplayClient(rec),
        tools=list(TOOLS.values()),
        system_message=SYSTEM,
        max_tool_iterations=5,
    )
    result = await agent.run(task=QUESTION)
    called = [
        c.name for m in result.messages if isinstance(m, ToolCallRequestEvent) for c in m.content
    ]
    return RunResult(result.messages[-1].to_text(), rec, called)


def run() -> RunResult:
    return asyncio.run(_run())
