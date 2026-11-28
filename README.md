<div align="center">

# Agent Frameworks Shootout

**What does an agent framework cost you? Same task, same tools, same model script, measured.**

[![CI](https://github.com/junaedcse/agent-frameworks-shootout/actions/workflows/ci.yml/badge.svg)](https://github.com/junaedcse/agent-frameworks-shootout/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1.x-1C3C3C?logo=langchain&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain--core-1.x-1C3C3C)
![AutoGen](https://img.shields.io/badge/AutoGen-AgentChat%200.7-0078D4)
![Coverage](https://img.shields.io/badge/coverage-99%25-22C55E)
![mypy](https://img.shields.io/badge/mypy-strict-2A6DB2)
![License](https://img.shields.io/badge/license-MIT-64748B)

</div>

---

> [!IMPORTANT]
> **What this achieves.** It separates *framework* cost from *model* cost. With the model replaced by an identical, recording script, every implementation solves the task in exactly 3 model calls, but they send different payloads. Each request is **10.7% (LangChain), 13.3% (LangGraph) and 32.1% (AutoGen) larger** than a plain-Python loop on the wire. Orchestration overhead ranges from **0.4 ms to 14 ms per task**, and cold-start import time from **0.03 s to 2.1 s**. These are the numbers to weigh against the features each framework gives you.

## Results

| Implementation | Model calls | Prompt tokens | vs. plain | Overhead p50 | Cold import | Transitive deps | Lines of code |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Plain Python loop | 3 | **1,278** | — | **0.4 ms** | **0.03 s** | **0** | 35 |
| LangChain core (`bind_tools` + loop) | 3 | 1,415 | +10.7% | 8.0 ms | 0.59 s | 33 | 19 |
| LangGraph (`create_react_agent`) | 3 | 1,448 | +13.3% | 14.2 ms | 2.10 s | 38 | **13** |
| AutoGen AgentChat (`AssistantAgent`) | 3 | 1,688 | +32.1% | 7.3 ms | 0.83 s | 12 | 24 |
| CrewAI | — | — | — | — | — | — | not measured¹ |
| LlamaIndex agents | — | — | — | — | — | — | not measured¹ |

<sub>¹ Their native dependencies (`google-re2`, `greenlet`) failed to build on the benchmark machine (Intel macOS, Python 3.11). Rather than estimate, they are left out; adding them is a 20-line module each. Raw data: [`results/metrics.json`](results/metrics.json).</sub>

<table>
<tr>
<td width="50%"><img src="results/tokens.png" alt="Tokens"/></td>
<td width="50%"><img src="results/latency.png" alt="Latency"/></td>
</tr>
</table>

### Reading the results

| Observation | Why it happens | When it matters |
|---|---|---|
| AutoGen sends the most tokens | Its tool schemas are **35% larger** (1,032 vs 762 tokens), and the tool definitions are re-sent on every call | High-volume, tool-heavy agents: tokens scale with calls × tools |
| LangGraph has the most overhead per task | Pregel scheduler, checkpoint-ready state channels, callbacks | Rarely: 14 ms is noise next to a 1–3 s model call |
| LangGraph is the shortest implementation | The prebuilt ReAct agent handles the tool loop, message state and stop condition | Team velocity, fewer loop bugs |
| LangGraph has the slowest cold start (2.1 s) | Large import graph | Serverless or CLI tools that start per request |
| Plain Python is the cheapest, but you own everything | No retries, streaming, persistence, tracing or human-in-the-loop | Prototypes, or teams with a strong platform layer |

**Bottom line:** at 3 model calls per task, framework overhead adds **≤ 14 ms** and **≤ 32% of prompt tokens**. Choose on features (state, persistence, human-in-the-loop, ecosystem), but check the token overhead at your call volume.

## Method

```mermaid
flowchart LR
    T([Same question<br/>+ same 2 tools]):::input --> P[Plain loop]:::impl
    T --> LC[LangChain core]:::impl
    T --> LG[LangGraph]:::impl
    T --> AG[AutoGen]:::impl
    P & LC & LG & AG --> R[[Recording scripted model<br/>same 3-step plan]]:::rec
    R --> M[(Wire-format payloads:<br/>messages + tool schemas)]:::store
    M --> X[Metrics: tokens · calls ·<br/>latency · imports · deps · LOC]:::out

    classDef input fill:#DBEAFE,stroke:#2563EB,color:#1E3A8A
    classDef impl fill:#EDE9FE,stroke:#7C3AED,color:#4C1D95
    classDef rec fill:#FEF3C7,stroke:#D97706,color:#78350F
    classDef store fill:#E0F2FE,stroke:#0284C7,color:#0C4A6E
    classDef out fill:#DCFCE7,stroke:#16A34A,color:#14532D
```

* **Task:** an expense-policy assistant must look up a hotel cap, apply it, convert to USD and answer. The expected answer is `292.00 USD`, and every run must call `get_policy_limit` then `convert_currency`; this is asserted 200 times per framework.
* **Scripted model:** a native chat-model class in each framework (`BaseChatModel` subclass for LangChain/LangGraph, `ReplayChatCompletionClient` subclass for AutoGen). Each replays the same plan and records exactly what it receives.
* **Fair token counting:** payloads are serialised to the **OpenAI wire format** before counting. LangChain uses `convert_to_openai_messages`; AutoGen's messages are mapped the same way its OpenAI client maps them. A first version counted `model_dump()` output, which inflated LangChain with internal metadata that is never sent; that was fixed before publishing. The tokenizer is the same approximate BPE counter for all frameworks, so the numbers are comparable *relative to each other*.
* **Latency** is in-process time per task with an instant model, i.e. pure orchestration cost (p50 of 200 runs).
* **Cold import** is the median of 5 fresh interpreters minus the interpreter baseline.

## Quickstart

```bash
git clone https://github.com/junaedcse/agent-frameworks-shootout.git
cd agent-frameworks-shootout
python -m venv .venv && source .venv/bin/activate
make install
make all                # lint → mypy --strict → tests → benchmark
```

Add a framework by writing `src/frameworkbench/impl_<name>.py` with a `run() -> RunResult` that wires the shared tools to a recording model, then register it in `harness/run.py`.

## Project layout

```text
src/frameworkbench/
├── task.py            # question, tools, scripted plan, recorder, token counter
├── scripted_models.py # recording scripted models for LangChain and AutoGen
├── impl_plain.py      # explicit loop
├── impl_langchain.py  # bind_tools + loop
├── impl_langgraph.py  # create_react_agent
└── impl_autogen.py    # AssistantAgent
harness/run.py         # benchmark + charts
```

## Quality gates

```text
ruff ✔   mypy --strict ✔   pytest ✔ 7 passed (99% coverage)   benchmark ✔ asserts correctness every run
```

## Limitations & next steps

- [ ] Add CrewAI and LlamaIndex on Linux CI, where wheels are available
- [ ] Multi-agent variant (supervisor + 2 workers) to measure coordination overhead
- [ ] Count tokens with real provider tokenizers (tiktoken, Anthropic)
- [ ] Measure streaming time-to-first-token overhead

## License

MIT © Md Junaedur Rahman
