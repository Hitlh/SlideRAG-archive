"""Production QQ runtime driven by environment variables.

Flow:
- QQ inbound -> MessageBus inbound
- inbound worker -> AgentLoop.process_message(...)
- Agent response -> MessageBus outbound
- outbound worker -> QQ send
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
from dataclasses import dataclass
from hashlib import md5
from pathlib import Path

from loguru import logger

if __package__ is None or __package__ == "":
    # Allow direct execution via: python rag_agent/channels/qq_runtime_prod.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rag_agent.agent.loop import AgentLoop
from rag_agent.bus.events import OutboundMessage
from rag_agent.bus.queue import MessageBus
from rag_agent.channels.qq import QQChannel, QQConfig
from rag_agent.llm import LiteLLMProvider, OpenAIProvider


def load_env_file(env_path: Path) -> None:
    """Load .env values into process env without overriding existing vars."""
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue

        if (value.startswith('"') and value.endswith('"')) or (
            value.startswith("'") and value.endswith("'")
        ):
            value = value[1:-1]

        os.environ.setdefault(key, value)


def get_env_str(name: str, default: str = "") -> str:
    value = os.getenv(name)
    if value is None:
        return default
    value = value.strip()
    return value if value else default


def get_env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    try:
        return int(value)
    except ValueError:
        logger.warning("Invalid integer for {}: {}, using default={}", name, value, default)
        return default


def get_env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    logger.warning("Invalid boolean for {}: {}, using default={}", name, value, default)
    return default


def parse_allow_from(raw: str) -> list[str]:
    values = [item.strip() for item in raw.split(",") if item.strip()]
    return values or ["*"]


@dataclass
class RuntimeSettings:
    openai_api_key: str
    openai_base_url: str
    text_llm_model: str
    vision_llm_model: str
    agent_provider: str
    agent_model: str
    litellm_api_key: str
    litellm_base_url: str
    litellm_provider_name: str
    embedding_model: str
    embedding_dim: int
    embedding_max_token_size: int
    parser: str
    parse_method: str
    enable_image_processing: bool
    enable_table_processing: bool
    enable_equation_processing: bool
    retrieve_top_k: int
    retrieve_chunk_top_k: int
    rag_working_dir: Path
    target_file_path: Path | None
    ingest_before_start: bool
    ingest_output_dir: Path
    qq_config: QQConfig


def load_settings() -> RuntimeSettings:
    # Load from repo-root .env first; shell exports can still override.
    load_env_file(Path(__file__).resolve().parents[2] / ".env")

    qq_config = QQConfig(
        enabled=get_env_bool("QQ_ENABLED", True),
        app_id=get_env_str("QQ_APP_ID", ""),
        secret=get_env_str("QQ_SECRET", ""),
        allow_from=parse_allow_from(get_env_str("QQ_ALLOW_FROM", "*")),
        msg_format=(
            get_env_str("QQ_MSG_FORMAT", "plain").lower()
            if get_env_str("QQ_MSG_FORMAT", "plain").lower() in ("plain", "markdown")
            else "plain"
        ),
    )

    target_file_raw = get_env_str("QQ_TARGET_FILE", "")
    target_file = Path(target_file_raw).expanduser().resolve() if target_file_raw else None

    return RuntimeSettings(
        openai_api_key=get_env_str("OPENAI_API_KEY", ""),
        openai_base_url=get_env_str("OPENAI_BASE_URL", "https://api.yunwu.ai/v1"),
        text_llm_model=get_env_str("TEXT_LLM_MODEL", "gpt-4o-mini"),
        vision_llm_model=get_env_str("VISION_LLM_MODEL", "gpt-4o"),
        agent_provider=get_env_str("AGENT_PROVIDER", "openai").lower(),
        agent_model=get_env_str("AGENT_MODEL", "gpt-4o"),
        litellm_api_key=get_env_str("LITELLM_API_KEY", ""),
        litellm_base_url=get_env_str("LITELLM_BASE_URL", ""),
        litellm_provider_name=get_env_str("LITELLM_PROVIDER_NAME", "").lower(),
        embedding_model=get_env_str("EMBEDDING_MODEL", "text-embedding-3-large"),
        embedding_dim=get_env_int("EMBEDDING_DIM", 3072),
        embedding_max_token_size=get_env_int("EMBEDDING_MAX_TOKEN_SIZE", 8192),
        parser=get_env_str("PARSER", "mineru"),
        parse_method=get_env_str("PARSE_METHOD", "auto"),
        enable_image_processing=get_env_bool("ENABLE_IMAGE_PROCESSING", True),
        enable_table_processing=get_env_bool("ENABLE_TABLE_PROCESSING", True),
        enable_equation_processing=get_env_bool("ENABLE_EQUATION_PROCESSING", True),
        retrieve_top_k=get_env_int("RETRIEVE_TOP_K", 20),
        retrieve_chunk_top_k=get_env_int("RETRIEVE_CHUNK_TOP_K", 20),
        rag_working_dir=Path(get_env_str("QQ_RAG_WORKING_DIR", "./rag_storage_qq_prod")).expanduser().resolve(),
        target_file_path=target_file,
        ingest_before_start=get_env_bool("QQ_INGEST_BEFORE_START", True),
        ingest_output_dir=Path(get_env_str("QQ_INGEST_OUTPUT_DIR", "./output")).expanduser().resolve(),
        qq_config=qq_config,
    )


def build_provider(settings: RuntimeSettings):
    if settings.agent_provider == "openai":
        if OpenAIProvider is None:
            raise RuntimeError("OpenAIProvider unavailable. Install openai dependency first.")
        if not settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is required when AGENT_PROVIDER=openai")
        return OpenAIProvider(
            api_key=settings.openai_api_key,
            api_base=settings.openai_base_url,
            default_model=settings.agent_model,
        )

    if settings.agent_provider == "litellm":
        if LiteLLMProvider is None:
            raise RuntimeError("LiteLLMProvider unavailable. Install litellm dependency first.")
        litellm_key = settings.litellm_api_key or settings.openai_api_key
        litellm_base = settings.litellm_base_url or settings.openai_base_url
        return LiteLLMProvider(
            api_key=litellm_key,
            api_base=litellm_base,
            default_model=settings.agent_model,
            provider_name=settings.litellm_provider_name or None,
        )

    raise RuntimeError(f"Unsupported AGENT_PROVIDER: {settings.agent_provider}")


def build_rag_instance(settings: RuntimeSettings):
    from lightrag.llm.openai import openai_complete_if_cache, openai_embed
    from lightrag.utils import EmbeddingFunc
    from raganything import RAGAnything, RAGAnythingConfig

    settings.rag_working_dir.mkdir(parents=True, exist_ok=True)

    config = RAGAnythingConfig(
        working_dir=str(settings.rag_working_dir),
        parser=settings.parser,
        parse_method=settings.parse_method,
        enable_image_processing=settings.enable_image_processing,
        enable_table_processing=settings.enable_table_processing,
        enable_equation_processing=settings.enable_equation_processing,
    )

    def llm_model_func(prompt, system_prompt=None, history_messages=None, **kwargs):
        return openai_complete_if_cache(
            settings.text_llm_model,
            prompt,
            system_prompt=system_prompt,
            history_messages=history_messages or [],
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            **kwargs,
        )

    def vision_model_func(
        prompt,
        system_prompt=None,
        history_messages=None,
        image_data=None,
        messages=None,
        **kwargs,
    ):
        if messages:
            return openai_complete_if_cache(
                settings.vision_llm_model,
                "",
                system_prompt=None,
                history_messages=[],
                messages=messages,
                api_key=settings.openai_api_key,
                base_url=settings.openai_base_url,
                **kwargs,
            )
        if image_data:
            payload_messages = [
                {"role": "system", "content": system_prompt} if system_prompt else None,
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{image_data}"},
                        },
                    ],
                },
            ]
            payload_messages = [m for m in payload_messages if m is not None]
            return openai_complete_if_cache(
                settings.vision_llm_model,
                "",
                system_prompt=None,
                history_messages=[],
                messages=payload_messages,
                api_key=settings.openai_api_key,
                base_url=settings.openai_base_url,
                **kwargs,
            )
        return llm_model_func(prompt, system_prompt, history_messages or [], **kwargs)

    embedding_func = EmbeddingFunc(
        embedding_dim=settings.embedding_dim,
        max_token_size=settings.embedding_max_token_size,
        func=lambda texts: openai_embed(
            texts,
            model=settings.embedding_model,
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
        ),
    )

    return RAGAnything(
        config=config,
        llm_model_func=llm_model_func,
        vision_model_func=vision_model_func,
        embedding_func=embedding_func,
    )


def build_session_key(channel: str, chat_id: str, file_path: Path | None, parse_method: str) -> str:
    file_part = "chat:default"
    if file_path is not None:
        resolved = file_path.expanduser().resolve()
        mtime = resolved.stat().st_mtime if resolved.exists() else None
        payload = json.dumps(
            {
                "file_path": str(resolved),
                "mtime": mtime,
                "parse_method": parse_method,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        file_part = f"file:{md5(payload.encode()).hexdigest()}"
    return f"{channel}:{chat_id}:{file_part}"


async def maybe_ingest_target_file(rag: object, settings: RuntimeSettings) -> None:
    if not settings.ingest_before_start:
        logger.info("Skipping QQ_INGEST_BEFORE_START (disabled)")
        return

    if settings.target_file_path is None:
        logger.warning("QQ_INGEST_BEFORE_START is enabled but QQ_TARGET_FILE is empty; skipping ingest")
        return

    target = settings.target_file_path.expanduser().resolve()
    if not target.exists():
        raise FileNotFoundError(f"QQ_TARGET_FILE does not exist: {target}")

    settings.ingest_output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Ingesting target document before runtime: {}", target)
    await rag.process_document_complete_with_page_topics(
        file_path=str(target),
        output_dir=str(settings.ingest_output_dir),
        parse_method=settings.parse_method,
    )
    logger.info("Document ingest completed: {}", target)


async def inbound_worker(bus: MessageBus, agent_loop: AgentLoop, settings: RuntimeSettings) -> None:
    while True:
        msg = await bus.consume_inbound()
        logger.info(
            "Inbound message: channel={}, chat_id={}, sender_id={}",
            msg.channel,
            msg.chat_id,
            msg.sender_id,
        )
        try:
            session_key = build_session_key(
                channel=msg.channel,
                chat_id=msg.chat_id,
                file_path=settings.target_file_path,
                parse_method=settings.parse_method,
            )
            result = await agent_loop.process_message(
                user_message=msg.content,
                channel=msg.channel,
                chat_id=msg.chat_id,
                session_key=session_key,
                file_path=settings.target_file_path,
                parse_method=settings.parse_method,
            )
            await bus.publish_outbound(
                OutboundMessage(
                    channel=msg.channel,
                    chat_id=msg.chat_id,
                    content=result.final_answer,
                    metadata={"message_id": msg.metadata.get("message_id")},
                )
            )
        except Exception as exc:
            logger.exception("Failed to process inbound QQ message: {}", exc)
            await bus.publish_outbound(
                OutboundMessage(
                    channel=msg.channel,
                    chat_id=msg.chat_id,
                    content=f"处理消息时出错：{exc}",
                    metadata={"message_id": msg.metadata.get("message_id")},
                )
            )


async def outbound_worker(bus: MessageBus, channel: QQChannel) -> None:
    while True:
        msg = await bus.consume_outbound()
        await channel.send(msg)


async def main() -> None:
    settings = load_settings()
    if not settings.qq_config.enabled:
        raise SystemExit("QQ_ENABLED is false; nothing to run")
    if not settings.qq_config.app_id or not settings.qq_config.secret:
        raise SystemExit("QQ_APP_ID and QQ_SECRET are required")

    provider = build_provider(settings)
    rag = build_rag_instance(settings)
    await maybe_ingest_target_file(rag, settings)

    agent_workspace = settings.rag_working_dir / "agent_loop_workspace"
    agent_workspace.mkdir(parents=True, exist_ok=True)
    agent_loop = AgentLoop(
        provider=provider,
        workspace=agent_workspace,
        rag=rag,
        model=settings.agent_model,
        retrieve_config={
            "mode": "hybrid",
            "top_k": settings.retrieve_top_k,
            "chunk_top_k": settings.retrieve_chunk_top_k,
        },
    )

    bus = MessageBus()
    qq_channel = QQChannel(config=settings.qq_config, bus=bus)

    logger.info("QQ runtime(prod) starting")
    logger.info("rag_working_dir={}", settings.rag_working_dir)
    logger.info("target_file_path={}", settings.target_file_path)
    logger.info("ingest_before_start={} ingest_output_dir={}", settings.ingest_before_start, settings.ingest_output_dir)
    logger.info("agent_provider={} agent_model={}", settings.agent_provider, settings.agent_model)

    stop_event = asyncio.Event()

    def _on_stop(*_args):
        stop_event.set()

    signal.signal(signal.SIGINT, _on_stop)
    signal.signal(signal.SIGTERM, _on_stop)

    qq_task = asyncio.create_task(qq_channel.start())
    in_task = asyncio.create_task(inbound_worker(bus, agent_loop, settings))
    out_task = asyncio.create_task(outbound_worker(bus, qq_channel))

    try:
        await stop_event.wait()
    finally:
        logger.info("Stopping QQ runtime(prod)...")
        await qq_channel.stop()
        for task in (qq_task, in_task, out_task):
            task.cancel()
        await asyncio.gather(qq_task, in_task, out_task, return_exceptions=True)
        logger.info("QQ runtime(prod) stopped")


if __name__ == "__main__":
    asyncio.run(main())
