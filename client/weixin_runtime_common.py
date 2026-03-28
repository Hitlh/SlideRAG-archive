"""Shared settings helpers for Weixin runtime.

Supports both:
- echo mode (loopback test)
- agent mode (RAG agent inference)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from hashlib import md5, sha256
from pathlib import Path

from client.utils import get_env_bool, get_env_int, get_env_str, load_env_file
from rag_agent.channels.weixin import WeixinConfig

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SWITCH_EXIT_CODE = 42
SWITCH_COMMAND = "/file"


def parse_allow_from(raw: str) -> list[str]:
    values = [item.strip() for item in raw.split(",") if item.strip()]
    return values or ["*"]


@dataclass
class WeixinRuntimeSettings:
    """Runtime settings for standalone Weixin runtime."""

    weixin_config: WeixinConfig
    runtime_mode: str
    echo_prefix: str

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
    runtime_state_dir: Path
    uploaded_docs_dir: Path
    target_file_path: Path | None
    ingest_output_dir: Path

    startup_notify_enabled: bool
    startup_notify_message: str
    startup_notify_chat_id: str


def load_settings(target_file_override: str | None = None) -> WeixinRuntimeSettings:
    """Load runtime settings from .env and process environment."""
    load_env_file(PROJECT_ROOT / ".env")

    state_dir = get_env_str("WEIXIN_STATE_DIR", str((PROJECT_ROOT / "rag_storage_weixin_runtime").resolve()))
    target_file_raw = (
        str(target_file_override or "").strip()
        if target_file_override is not None
        else get_env_str("WEIXIN_TARGET_FILE", "")
    )
    target_file = Path(target_file_raw).expanduser().resolve() if target_file_raw else None

    cfg = WeixinConfig(
        enabled=get_env_bool("WEIXIN_ENABLED", True),
        allow_from=parse_allow_from(get_env_str("WEIXIN_ALLOW_FROM", "*")),
        base_url=get_env_str("WEIXIN_BASE_URL", "https://ilinkai.weixin.qq.com"),
        route_tag=get_env_str("WEIXIN_ROUTE_TAG", "") or None,
        token=get_env_str("WEIXIN_TOKEN", ""),
        state_dir=state_dir,
        poll_timeout=get_env_int("WEIXIN_POLL_TIMEOUT", 35),
    )
    runtime_mode = get_env_str("WEIXIN_RUNTIME_MODE", "agent").lower()
    if runtime_mode not in {"agent", "echo"}:
        runtime_mode = "agent"

    return WeixinRuntimeSettings(
        weixin_config=cfg,
        runtime_mode=runtime_mode,
        echo_prefix=get_env_str("WEIXIN_ECHO_PREFIX", "echo: "),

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

        rag_working_dir=Path(
            get_env_str("WEIXIN_RAG_WORKING_DIR", "./rag_storage_by_file_weixin")
        ).expanduser().resolve(),
        runtime_state_dir=Path(
            get_env_str("WEIXIN_RUNTIME_STATE_DIR", "./rag_storage_weixin_runtime")
        ).expanduser().resolve(),
        uploaded_docs_dir=Path(
            get_env_str("WEIXIN_UPLOADED_DOCS_DIR", "./uploaded_docs")
        ).expanduser().resolve(),
        target_file_path=target_file,
        ingest_output_dir=Path(get_env_str("WEIXIN_INGEST_OUTPUT_DIR", "./output")).expanduser().resolve(),
        startup_notify_enabled=get_env_bool("WEIXIN_STARTUP_NOTIFY_ENABLED", True),
        startup_notify_message=get_env_str("WEIXIN_STARTUP_NOTIFY_MESSAGE", "agent is ready."),
        startup_notify_chat_id=get_env_str("WEIXIN_STARTUP_NOTIFY_CHAT_ID", ""),
    )


def compute_file_sha256(file_path: Path) -> str:
    """Compute file hash used for per-document working directory."""
    hasher = sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def resolve_effective_rag_working_dir(settings: WeixinRuntimeSettings) -> Path:
    """Match app.py behavior: each target file gets its own working_dir by file hash."""
    base_dir = settings.rag_working_dir
    if settings.target_file_path is None:
        return base_dir / "chat_default"

    target = settings.target_file_path.expanduser().resolve()
    if not target.exists() or not target.is_file():
        raise FileNotFoundError(f"target_file_path does not exist: {target}")

    file_hash = compute_file_sha256(target)
    return base_dir / file_hash


def build_session_key(channel: str, chat_id: str, file_path: Path | None, parse_method: str) -> str:
    """Build channel+chat+file scoped key for stable QA session continuity."""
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


def parse_switch_command(content: str) -> str | None:
    """Parse '/file <name>' command. Return None when not a switch command."""
    text = (content or "").strip()
    if not text:
        return None

    parts = text.split(maxsplit=1)
    if not parts:
        return None
    if parts[0].lower() != SWITCH_COMMAND:
        return None
    if len(parts) == 1:
        return ""
    return parts[1].strip()


def resolve_uploaded_file(settings: WeixinRuntimeSettings, file_name: str) -> Path | None:
    """Resolve a file by basename under uploaded_docs_dir."""
    candidate_name = Path(file_name).name
    if candidate_name != file_name:
        return None

    candidate = settings.uploaded_docs_dir / candidate_name
    if not candidate.exists() or not candidate.is_file():
        return None
    return candidate.resolve()


def switch_request_path(settings: WeixinRuntimeSettings) -> Path:
    """Return stable request path used for supervisor-worker handoff."""
    return settings.runtime_state_dir / "weixin_runtime_switch_request.json"


def write_switch_request(settings: WeixinRuntimeSettings, target_file_path: Path, trigger_chat_id: str) -> None:
    """Persist a file-switch request for supervisor to read after worker exits."""
    settings.runtime_state_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "target_file_path": str(target_file_path.resolve()),
        "trigger_chat_id": trigger_chat_id,
    }
    switch_request_path(settings).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def read_switch_request(settings: WeixinRuntimeSettings) -> tuple[Path, str] | None:
    """Read supervisor switch request and return target path + trigger chat id."""
    req_path = switch_request_path(settings)
    if not req_path.exists():
        return None

    data = json.loads(req_path.read_text(encoding="utf-8"))
    target = str(data.get("target_file_path", "") or "").strip()
    if not target:
        return None
    trigger_chat_id = str(data.get("trigger_chat_id", "") or "").strip()
    return Path(target).expanduser().resolve(), trigger_chat_id
