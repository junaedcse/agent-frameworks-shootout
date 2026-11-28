"""Deterministic, recording stand-ins for an LLM in each framework's native interface."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from autogen_core import FunctionCall
from autogen_core.models import CreateResult, LLMMessage, RequestUsage
from autogen_ext.models.replay import ReplayChatCompletionClient
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    SystemMessage,
    convert_to_openai_messages,
)
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import Field

from frameworkbench.task import PLAN, Recorder


class ScriptedChatModel(BaseChatModel):
    """LangChain chat model that replays ``PLAN`` and records every request."""

    recorder: Recorder
    step: int = 0
    tools: list[dict[str, Any]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> ScriptedChatModel:
        self.tools = [convert_to_openai_tool(t) for t in tools]
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        system = next((str(m.content) for m in messages if isinstance(m, SystemMessage)), None)
        wire = convert_to_openai_messages(messages)  # what a provider integration sends
        self.recorder.record([json.dumps(m) for m in wire], self.tools, system)
        step = PLAN[self.step]
        self.step += 1
        if isinstance(step, str):
            msg = AIMessage(content=step)
        else:
            msg = AIMessage(
                content="",
                tool_calls=[
                    {"name": n, "args": a, "id": f"call_{self.step}_{i}"}
                    for i, (n, a) in enumerate(step)
                ],
            )
        return ChatResult(generations=[ChatGeneration(message=msg)])


class RecordingReplayClient(ReplayChatCompletionClient):
    """AutoGen model client replaying ``PLAN`` while recording prompts and tool schemas."""

    def __init__(self, recorder: Recorder) -> None:
        results: list[str | CreateResult] = []
        for i, step in enumerate(PLAN):
            if isinstance(step, str):
                results.append(step)
            else:
                calls = [
                    FunctionCall(id=f"call_{i}_{j}", name=n, arguments=json.dumps(a))
                    for j, (n, a) in enumerate(step)
                ]
                results.append(
                    CreateResult(
                        finish_reason="function_calls",
                        content=calls,
                        usage=RequestUsage(prompt_tokens=0, completion_tokens=0),
                        cached=False,
                    )
                )
        super().__init__(
            results,
            model_info={
                "vision": False,
                "function_calling": True,
                "json_output": False,
                "family": "unknown",
                "structured_output": False,
            },
        )
        self._recorder = recorder

    async def create(
        self, messages: Sequence[LLMMessage], *, tools: Sequence[Any] = (), **kwargs: Any
    ) -> CreateResult:
        system = next(
            (
                str(getattr(m, "content", ""))
                for m in messages
                if type(m).__name__ == "SystemMessage"
            ),
            None,
        )
        schemas = [dict(t.schema) if hasattr(t, "schema") else dict(t) for t in tools]
        self._recorder.record([json.dumps(_to_wire(m)) for m in messages], schemas, system)
        return await super().create(messages, tools=tools, **kwargs)


def lc_tools() -> list[BaseTool]:
    from langchain_core.tools import tool

    from frameworkbench.task import TOOLS

    return [tool(f) for f in TOOLS.values()]


def _to_wire(m: LLMMessage) -> dict[str, Any]:
    """OpenAI wire format for AutoGen messages (mirrors autogen-ext's OpenAI client)."""
    kind = type(m).__name__
    content: Any = getattr(m, "content", "")
    if kind == "SystemMessage":
        return {"role": "system", "content": content}
    if kind == "UserMessage":
        return {"role": "user", "content": content}
    if kind == "AssistantMessage":
        if isinstance(content, list):
            return {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {"name": c.name, "arguments": c.arguments},
                    }
                    for c in content
                ],
            }
        return {"role": "assistant", "content": content}
    return {
        "role": "tool",
        "content": [{"tool_call_id": r.call_id, "content": r.content} for r in content],
    }
