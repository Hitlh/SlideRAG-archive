"""Standalone QQ runtime: inbound -> AgentLoop.process_message -> outbound QQ send."""

from __future__ import annotations

import asyncio
import json
import signal
import sys
from dataclasses import dataclass
from hashlib import md5
from pathlib import Path

from loguru import logger


if __package__ is None or __package__ == "":
    # Allow direct execution via: python rag_agent/channels/qq_runtime.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rag_agent.agent.loop import AgentLoop
from rag_agent.bus.events import OutboundMessage
from rag_agent.bus.queue import MessageBus
from rag_agent.channels.qq import QQChannel, QQConfig
from rag_agent.llm import LiteLLMProvider, OpenAIProvider


# Test-friendly static configuration.
# Edit this block directly instead of exporting environment variables.
RUNTIME_CONFIG: dict[str, object] = {
    "openai_api_key": "",
    "openai_base_url": "https://yunwu.ai/v1",
    "text_llm_model": "gpt-4o-mini",
    "vision_llm_model": "gpt-4o",
    "agent_provider": "openai",  # openai | litellm
    "agent_model": "gpt-4o",
    "litellm_api_key": "",
    "litellm_base_url": "",
    "litellm_provider_name": "",
    "embedding_model": "text-embedding-3-large",
    "embedding_dim": 3072,
    "embedding_max_token_size": 8192,
    "parser": "mineru",
    "parse_method": "auto",
    "enable_image_processing": True,
    "enable_table_processing": True,
    "enable_equation_processing": True,
    "retrieve_top_k": 20,
    "retrieve_chunk_top_k": 20,
    "rag_working_dir": "./rag_storage_qq_test",
    "target_file_path": "example1.pdf",  # e.g. "./uploaded_docs/your.pdf"
    "ingest_before_start": True,
    "ingest_output_dir": "./output",
    "qq": {
        "enabled": True,
        "app_id": "",
        "secret": "",
        "allow_from": [""],
        "msg_format": "plain",  # plain | markdown
    },
}


@dataclass
class RuntimeSettings:
    """QQ runtime settings loaded from env."""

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
    """Load runtime settings from in-code RUNTIME_CONFIG."""
    cfg = dict(RUNTIME_CONFIG)
    qq_raw = cfg.get("qq", {})
    if not isinstance(qq_raw, dict):
        qq_raw = {}

    allow_from_raw = qq_raw.get("allow_from", ["*"])
    if isinstance(allow_from_raw, str):
        qq_allow_from = [item.strip() for item in allow_from_raw.split(",") if item.strip()]
    elif isinstance(allow_from_raw, list):
        qq_allow_from = [str(item).strip() for item in allow_from_raw if str(item).strip()]
    else:
        qq_allow_from = ["*"]
    if not qq_allow_from:
        qq_allow_from = ["*"]

    msg_format = str(qq_raw.get("msg_format", "plain")).strip().lower()
    if msg_format not in ("plain", "markdown"):
        msg_format = "plain"

    qq_config = QQConfig(
        enabled=bool(qq_raw.get("enabled", True)),
        app_id=str(qq_raw.get("app_id", "") or "").strip(),
        secret=str(qq_raw.get("secret", "") or "").strip(),
        allow_from=qq_allow_from,
        msg_format=msg_format,
    )

    target_file_raw = str(cfg.get("target_file_path", "") or "").strip()
    target_file = Path(target_file_raw).expanduser().resolve() if target_file_raw else None

    return RuntimeSettings(
        openai_api_key=str(cfg.get("openai_api_key", "") or "").strip(),
        openai_base_url=str(cfg.get("openai_base_url", "https://api.yunwu.ai/v1") or "").strip(),
        text_llm_model=str(cfg.get("text_llm_model", "gpt-4o-mini") or "").strip(),
        vision_llm_model=str(cfg.get("vision_llm_model", "gpt-4o") or "").strip(),
        agent_provider=str(cfg.get("agent_provider", "openai") or "").strip().lower(),
        agent_model=str(cfg.get("agent_model", "gpt-4o") or "").strip(),
        litellm_api_key=str(cfg.get("litellm_api_key", "") or "").strip(),
        litellm_base_url=str(cfg.get("litellm_base_url", "") or "").strip(),
        litellm_provider_name=str(cfg.get("litellm_provider_name", "") or "").strip().lower(),
        embedding_model=str(cfg.get("embedding_model", "text-embedding-3-large") or "").strip(),
        embedding_dim=int(cfg.get("embedding_dim", 3072)),
        embedding_max_token_size=int(cfg.get("embedding_max_token_size", 8192)),
        parser=str(cfg.get("parser", "mineru") or "").strip(),
        parse_method=str(cfg.get("parse_method", "auto") or "").strip(),
        enable_image_processing=bool(cfg.get("enable_image_processing", True)),
        enable_table_processing=bool(cfg.get("enable_table_processing", True)),
        enable_equation_processing=bool(cfg.get("enable_equation_processing", True)),
        retrieve_top_k=int(cfg.get("retrieve_top_k", 20)),
        retrieve_chunk_top_k=int(cfg.get("retrieve_chunk_top_k", 20)),
        rag_working_dir=Path(str(cfg.get("rag_working_dir", "./rag_storage") or "./rag_storage")).expanduser().resolve(),
        target_file_path=target_file,
        ingest_before_start=bool(cfg.get("ingest_before_start", True)),
        ingest_output_dir=Path(str(cfg.get("ingest_output_dir", "./output") or "./output")).expanduser().resolve(),
        qq_config=qq_config,
    )


def build_provider(settings: RuntimeSettings):
    """Build agent provider using the same strategy as app.py."""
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
    """Build RAGAnything engine compatible with app.py setup."""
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
    """Build a channel+chat+file scoped key for stable multi-user file QA sessions."""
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


async def inbound_worker(bus: MessageBus, agent_loop: AgentLoop, settings: RuntimeSettings) -> None:
    """Consume inbound queue, call AgentLoop.process_message, publish outbound."""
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
    """Consume outbound queue and deliver through QQ channel."""
    while True:
        msg = await bus.consume_outbound()
        await channel.send(msg)


async def maybe_ingest_target_file(rag: object, settings: RuntimeSettings) -> None:
    """Optionally ingest target file before starting the chat runtime."""
    if not settings.ingest_before_start:
        logger.info("Skipping ingest_before_start (disabled)")
        return

    if settings.target_file_path is None:
        logger.warning("ingest_before_start is enabled but target_file_path is empty; skipping ingest")
        return

    target = settings.target_file_path.expanduser().resolve()
    if not target.exists():
        raise FileNotFoundError(f"target_file_path does not exist: {target}")

    settings.ingest_output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Ingesting target document before runtime: {}", target)

    # Keep behavior aligned with rag_agent.agent.validate_loop.
    await rag.process_document_complete_with_page_topics(
        file_path=str(target),
        output_dir=str(settings.ingest_output_dir),
        parse_method=settings.parse_method,
    )

    logger.info("Document ingest completed: {}", target)


async def main() -> None:
    """Start QQ runtime and bridge inbound messages to rag_agent loop."""
    settings = load_settings()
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

    logger.info("QQ runtime starting")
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
        logger.info("Stopping QQ runtime...")
        await qq_channel.stop()
        for task in (qq_task, in_task, out_task):
            task.cancel()
        await asyncio.gather(qq_task, in_task, out_task, return_exceptions=True)
        logger.info("QQ runtime stopped")


if __name__ == "__main__":
    asyncio.run(main())
