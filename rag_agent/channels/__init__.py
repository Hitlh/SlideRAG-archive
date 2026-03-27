"""Chat channel adapters for rag_agent."""

from .base import BaseChannel
from .qq import QQChannel, QQConfig

__all__ = ["BaseChannel", "QQChannel", "QQConfig"]
