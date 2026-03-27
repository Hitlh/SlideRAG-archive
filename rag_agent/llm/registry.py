"""Minimal provider registry for GPT and Claude only."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ProviderSpec:
    """Provider metadata used by LiteLLMProvider."""

    name: str
    keywords: tuple[str, ...]
    env_key: str
    supports_prompt_caching: bool = False


PROVIDERS: tuple[ProviderSpec, ...] = (
    ProviderSpec(
        name="anthropic",
        keywords=("anthropic", "claude"),
        env_key="ANTHROPIC_API_KEY",
        supports_prompt_caching=True,
    ),
    ProviderSpec(
        name="openai",
        keywords=("openai", "gpt"),
        env_key="OPENAI_API_KEY",
        supports_prompt_caching=False,
    ),
)


def find_by_model(model: str) -> ProviderSpec | None:
    """Match provider by model string (case-insensitive)."""
    model_lower = model.lower()
    model_prefix = model_lower.split("/", 1)[0] if "/" in model_lower else ""

    for spec in PROVIDERS:
        if model_prefix == spec.name:
            return spec

    for spec in PROVIDERS:
        if any(kw in model_lower for kw in spec.keywords):
            return spec

    return None


def find_by_name(name: str) -> ProviderSpec | None:
    """Find provider by registry name."""
    for spec in PROVIDERS:
        if spec.name == name:
            return spec
    return None
