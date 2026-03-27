"""Manual validation script for LiteLLMProvider (GPT/Claude only).

Usage examples:
    # GPT
    OPENAI_API_KEY=... LLM_MODEL=gpt-4o-mini python -m rag_agent.llm.validate_litellm_provider

    # Claude
    ANTHROPIC_API_KEY=... LLM_MODEL=claude-3-5-sonnet-latest python -m rag_agent.llm.validate_litellm_provider

Optional env:
    LLM_API_BASE=http://localhost:8000/v1
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rag_agent.llm.litellm_provider import LiteLLMProvider


def _pick_api_key(model: str) -> str:
    model_lower = model.lower()
    if "claude" in model_lower or model_lower.startswith("anthropic/"):
        return os.getenv("ANTHROPIC_API_KEY", "").strip()
    return os.getenv("OPENAI_API_KEY", "").strip()


async def main() -> None:
    model = os.getenv("LLM_MODEL", "gpt-4o-mini").strip()
    api_base = os.getenv("LLM_API_BASE", "").strip() or None
    api_key = _pick_api_key(model)

    if not api_key:
        raise SystemExit("Missing API key for selected model. Set OPENAI_API_KEY or ANTHROPIC_API_KEY.")

    provider = LiteLLMProvider(api_key=api_key, api_base=api_base, default_model=model)

    print("[1/2] validating plain chat...")
    plain = await provider.chat(messages=[{"role": "user", "content": "请回复: provider ok"}])
    print("finish_reason:", plain.finish_reason)
    print("content:", plain.content)
    print("usage:", plain.usage)

    print("\n[2/2] validating tool call output...")
    tools = [
        {
            "type": "function",
            "function": {
                "name": "retrieve",
                "description": "Retrieve passages for a query.",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            },
        }
    ]

    tool_resp = await provider.chat(
        messages=[
            {
                "role": "system",
                "content": "This is a tool-calling compliance test. Use the retrieve tool exactly once.",
            },
            {
                "role": "user",
                "content": "请帮我检索这个主题: agent loop 最小实现",
            }
        ],
        tools=tools,
        tool_choice={"type": "function", "function": {"name": "retrieve"}},
    )

    print("finish_reason:", tool_resp.finish_reason)
    print("content:", tool_resp.content)
    print("tool_calls_count:", len(tool_resp.tool_calls))
    if tool_resp.tool_calls:
        tc = tool_resp.tool_calls[0]
        print("first_tool:", tc.name)
        print("first_args:", tc.arguments)
    else:
        print("no tool call returned; check model/tool-call support")


if __name__ == "__main__":
    asyncio.run(main())
