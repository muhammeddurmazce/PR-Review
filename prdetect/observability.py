"""Langfuse Cloud tracing for LangChain and LangGraph runs.

Reads `LANGFUSE_SECRET_KEY`, `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_BASE_URL` from
`.env` or the environment (`prdetect/settings.py`). When the keys are absent, or
when a stage runs with `--dry-run`, `--stub` or `--no-langfuse`, tracing stays
off and every helper is a no-op.
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Sequence

from langchain_core.runnables import RunnableConfig

from prdetect import settings

DEFAULT_LANGFUSE_BASE_URL = "https://cloud.langfuse.com"


def is_configured(env_file: Path | None = None) -> bool:
    """True when both Langfuse Cloud API keys are available."""
    values = settings.load(env_file)
    return bool(values.get(settings.LANGFUSE_SECRET_KEY) and values.get(settings.LANGFUSE_PUBLIC_KEY))


def configure_env(env_file: Path | None = None) -> bool:
    """Export `.env` Langfuse keys into `os.environ` so the Langfuse SDK sees them."""
    values = settings.load(env_file)
    secret = values.get(settings.LANGFUSE_SECRET_KEY)
    public = values.get(settings.LANGFUSE_PUBLIC_KEY)
    if not (secret and public):
        return False
    base_url = (
        values.get(settings.LANGFUSE_BASE_URL)
        or values.get(settings.LANGFUSE_HOST)
        or DEFAULT_LANGFUSE_BASE_URL
    )
    os.environ.setdefault(settings.LANGFUSE_SECRET_KEY, secret)
    os.environ.setdefault(settings.LANGFUSE_PUBLIC_KEY, public)
    os.environ.setdefault(settings.LANGFUSE_BASE_URL, base_url)
    return True


def create_callback_handler(
    enabled: bool = True,
    env_file: Path | None = None,
) -> Any | None:
    """Return a Langfuse `CallbackHandler` when configured and enabled, else None."""
    if not enabled or not configure_env(env_file):
        return None
    try:
        from langfuse.langchain import CallbackHandler

        return CallbackHandler()
    except Exception:
        return None


def build_config(
    *,
    run_name: str,
    session_id: str | None = None,
    tags: Sequence[str] = (),
    metadata: dict[str, Any] | None = None,
    enabled: bool = True,
    env_file: Path | None = None,
    callbacks: Sequence[Any] | None = None,
) -> RunnableConfig:
    """Build a LangChain `RunnableConfig` wired with Langfuse tracing attributes."""
    tag_list = [str(t) for t in tags if t]
    meta: dict[str, Any] = dict(metadata or {})
    if session_id:
        meta["langfuse_session_id"] = session_id
    if run_name:
        meta["langfuse_trace_name"] = run_name
    if tag_list:
        meta["langfuse_tags"] = tag_list

    cb_list: list[Any] = list(callbacks or [])
    if not cb_list and enabled:
        handler = create_callback_handler(enabled=enabled, env_file=env_file)
        if handler is not None:
            cb_list.append(handler)

    config: RunnableConfig = {
        "run_name": run_name,
        "tags": tag_list,
        "metadata": meta,
    }
    if cb_list:
        config["callbacks"] = cb_list
    return config


@contextmanager
def trace_attributes(
    *,
    trace_name: str | None = None,
    session_id: str | None = None,
    tags: Sequence[str] = (),
    metadata: dict[str, Any] | None = None,
    enabled: bool = True,
    env_file: Path | None = None,
) -> Iterator[None]:
    """Propagate Langfuse trace attributes across nested LangChain/LangGraph calls."""
    if not enabled or not configure_env(env_file):
        yield
        return
    try:
        from langfuse import propagate_attributes

        str_meta = {str(k): str(v) for k, v in (metadata or {}).items() if v is not None}
        with propagate_attributes(
            trace_name=trace_name,
            session_id=session_id,
            tags=[str(t) for t in tags if t] or None,
            metadata=str_meta or None,
        ):
            yield
    except Exception:
        yield


def flush(enabled: bool = True, env_file: Path | None = None) -> None:
    """Flush pending Langfuse spans before process exit."""
    if not enabled or not is_configured(env_file):
        return
    try:
        from langfuse import get_client

        get_client().flush()
    except Exception:
        pass
