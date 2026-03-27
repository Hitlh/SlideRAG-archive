"""Minimal LiteLLM provider for GPT and Claude models."""

from __future__ import annotations

import json
import os
import secrets
import string
from typing import Any

import litellm
from litellm import acompletion

from .base import LLMProvider, LLMResponse, ToolCallRequest
from .registry import find_by_model, find_by_name

_ALNUM = string.ascii_letters + string.digits
_ALLOWED_MSG_KEYS = frozenset({"role", "content", "tool_calls", "tool_call_id", "name"})
_ANTHROPIC_EXTRA_KEYS = frozenset({"thinking_blocks"})


def _short_tool_id() -> str:
    return "".join(secrets.choice(_ALNUM) for _ in range(9))


class LiteLLMProvider(LLMProvider):
    """LiteLLM-based provider that supports only OpenAI GPT and Anthropic Claude."""

    def __init__(
        self,
        api_key: str,
        api_base: str | None = None,
        default_model: str = "claude-3-5-sonnet-latest",
        provider_name: str | None = None,
    ) -> None:
        super().__init__(api_key=api_key, api_base=api_base, default_model=default_model)
        self.provider_name = provider_name

        litellm.suppress_debug_info = True
        litellm.drop_params = True

        spec = self._resolve_spec(default_model)
        if spec:
            os.environ.setdefault(spec.env_key, api_key)

    def _resolve_spec(self, model: str) -> Any:
        if self.provider_name:
            spec = find_by_name(self.provider_name)
            if spec:
                return spec
        return find_by_model(model)

    @staticmethod
    def _resolve_litellm_model(model: str, provider_name: str) -> str:
        """Normalize to provider/model so LiteLLM can route reliably."""
        if "/" in model:
            return model
        return f"{provider_name}/{model}"

    @staticmethod
    def _resolve_api_base(api_base: str | None, provider_name: str) -> str | None:
        """Normalize api_base to avoid duplicated provider path segments."""
        if not api_base:
            return None

        normalized = api_base.rstrip("/")
        if provider_name == "anthropic" and normalized.endswith("/v1"):
            # LiteLLM Anthropic path is /v1/messages; keeping /v1 in base causes /v1/v1/messages.
            normalized = normalized[:-3]

        return normalized

    @staticmethod
    def _resolve_tool_choice(
        tool_choice: str | dict[str, Any] | None,
        provider_name: str,
    ) -> str | dict[str, Any] | None:
        """Keep OpenAI-spec tool_choice format for all providers.

        LiteLLM validates tool_choice against OpenAI-style schema. We intentionally
        avoid provider-specific rewrites here.
        """
        if tool_choice is None:
            return None
        return tool_choice

    @staticmethod
    def _sanitize_messages(messages: list[dict[str, Any]], extra_keys: frozenset[str]) -> list[dict[str, Any]]:
        allowed = _ALLOWED_MSG_KEYS | extra_keys
        cleaned: list[dict[str, Any]] = []
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            item = {k: v for k, v in msg.items() if k in allowed}
            if item.get("role") == "assistant" and "content" not in item:
                item["content"] = None
            cleaned.append(item)
        return cleaned

    @staticmethod
    def _extra_msg_keys(model: str) -> frozenset[str]:
        model_lower = model.lower()
        if "claude" in model_lower or model_lower.startswith("anthropic/"):
            return _ANTHROPIC_EXTRA_KEYS
        return frozenset()

    @staticmethod
    def _apply_cache_control(
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
        patched_messages: list[dict[str, Any]] = []
        for msg in messages:
            if msg.get("role") == "system":
                content = msg.get("content")
                if isinstance(content, str):
                    msg = {
                        **msg,
                        "content": [
                            {
                                "type": "text",
                                "text": content,
                                "cache_control": {"type": "ephemeral"},
                            }
                        ],
                    }
            patched_messages.append(msg)

        patched_tools = tools
        if tools:
            patched_tools = list(tools)
            patched_tools[-1] = {**patched_tools[-1], "cache_control": {"type": "ephemeral"}}

        return patched_messages, patched_tools

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.2,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> LLMResponse:
        requested_model = model or self.get_default_model()
        spec = self._resolve_spec(requested_model)

        if spec is None:
            return LLMResponse(
                content=f"Error calling LiteLLM: unsupported model '{requested_model}'. Only GPT/Claude are allowed.",
                finish_reason="error",
            )

        selected_model = self._resolve_litellm_model(requested_model, spec.name)

        if self.api_key and spec.env_key:
            os.environ.setdefault(spec.env_key, self.api_key)

        safe_messages = self._sanitize_messages(messages, self._extra_msg_keys(selected_model))
        safe_tools = tools
        if spec.supports_prompt_caching:
            safe_messages, safe_tools = self._apply_cache_control(safe_messages, safe_tools)

        kwargs: dict[str, Any] = {
            "model": selected_model,
            "messages": safe_messages,
            "max_tokens": max(1, max_tokens),
            "temperature": temperature,
            "api_key": self.api_key,
        }
        resolved_api_base = self._resolve_api_base(self.api_base, spec.name)
        if resolved_api_base:
            kwargs["api_base"] = resolved_api_base
        if safe_tools:
            kwargs["tools"] = safe_tools
            resolved_tool_choice = self._resolve_tool_choice(tool_choice or "auto", spec.name)
            kwargs["tool_choice"] = resolved_tool_choice

        try:
            response = await acompletion(**kwargs)
            return self._parse_response(response)
        except Exception as exc:
            return LLMResponse(content=f"Error calling LiteLLM: {exc}", finish_reason="error")

    def _parse_response(self, response: Any) -> LLMResponse:
        choice = response.choices[0]
        message = choice.message

        tool_calls: list[ToolCallRequest] = []
        for tc in message.tool_calls or []:
            raw_args = tc.function.arguments
            if isinstance(raw_args, dict):
                args = raw_args
            elif isinstance(raw_args, str):
                try:
                    parsed = json.loads(raw_args)
                    args = parsed if isinstance(parsed, dict) else {"_raw": raw_args}
                except json.JSONDecodeError:
                    args = {"_raw": raw_args}
            else:
                args = {}

            tool_calls.append(
                ToolCallRequest(
                    id=getattr(tc, "id", None) or _short_tool_id(),
                    name=tc.function.name,
                    arguments=args,
                )
            )

        usage_data: dict[str, int] = {}
        usage = getattr(response, "usage", None)
        if usage:
            usage_data = {
                "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
                "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
                "total_tokens": getattr(usage, "total_tokens", 0) or 0,
            }

        return LLMResponse(
            content=message.content,
            tool_calls=tool_calls,
            finish_reason=choice.finish_reason or "stop",
            usage=usage_data,
        )
