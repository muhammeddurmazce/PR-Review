"""The model client layer, built on LangChain's `ChatOllama`.

Ollama constrains decoding to the JSON schema passed in `format`, so an answer
always has the shape the contract asks for. `SilentStub` answers every call with
no findings, which lets the pipeline run end to end without a server.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Iterator, Mapping, Protocol, Sequence
from uuid import uuid4

import httpx
import ollama as ollama_sdk
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    ChatMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from langchain_ollama import ChatOllama

from prdetect.detect import contract

DEFAULT_BASE_URL = "http://localhost:11434"


@dataclass(frozen=True)
class Response:
    """One model reply and what it cost; `prompt_tokens` is counted by the server."""

    text: str
    # What the model produced before the answer, when thinking is on. Ollama
    # returns it in its own field, so the schema still constrains the answer.
    thinking: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    duration_ms: int = 0
    error: str = ""
    raw: dict = field(default_factory=dict)


class Client(Protocol):
    name: str

    def complete(
        self,
        system: str,
        user: str,
        schema: dict,
        config: RunnableConfig | None = None,
    ) -> Response: ...


class PrDetectChatOllama(ChatOllama):
    """`ChatOllama` configured for non-streaming schema-constrained and tool-calling turns."""

    def _create_chat_stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> Iterator[Mapping[str, Any] | str]:
        if not self._client:
            raise RuntimeError("Ollama sync client is not initialized.")
        kwargs.setdefault("stream", False)
        chat_params = self._chat_params(messages, stop, **kwargs)
        if chat_params["stream"]:
            yield from self._client.chat(**chat_params)
            return

        tool_names = [
            msg.name if isinstance(msg, ToolMessage) else None
            for msg in messages
        ]
        cleaned_messages: list[dict[str, Any]] = []
        for idx, raw_msg in enumerate(chat_params.get("messages") or []):
            entry = dict(raw_msg)
            if not entry.get("images"):
                entry.pop("images", None)
            if idx < len(tool_names) and tool_names[idx] and entry.get("role") == "tool":
                entry.setdefault("tool_name", tool_names[idx])
            cleaned_messages.append(entry)

        payload: dict[str, Any] = {
            k: v for k, v in chat_params.items() if v is not None
        }
        payload["messages"] = cleaned_messages
        if not payload.get("tools"):
            payload.pop("tools", None)

        document = self._client._request_raw("POST", "/api/chat", json=payload).json()
        if isinstance(document, dict):
            document = dict(document)
            document.setdefault("done", True)
            msg = document.get("message")
            if isinstance(msg, dict) and msg.get("thinking"):
                document.setdefault("thinking", msg["thinking"])
        yield document


def to_langchain_messages(messages: Sequence[dict[str, Any] | BaseMessage]) -> list[BaseMessage]:
    """Convert raw role/content dicts or LangChain messages into `list[BaseMessage]`."""
    out: list[BaseMessage] = []
    for item in messages:
        if isinstance(item, BaseMessage):
            out.append(item)
            continue
        role = item.get("role", "user")
        content = str(item.get("content") or "")
        if role == "system":
            out.append(SystemMessage(content=content))
        elif role == "user":
            out.append(HumanMessage(content=content))
        elif role == "assistant":
            raw_calls = item.get("tool_calls") or []
            lc_calls = []
            for tc in raw_calls:
                fn = tc.get("function") or {}
                args = fn.get("arguments") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {}
                lc_calls.append({
                    "name": fn.get("name", ""),
                    "args": args if isinstance(args, dict) else {},
                    "id": tc.get("id") or str(uuid4()),
                    "type": "tool_call",
                })
            out.append(AIMessage(content=content, tool_calls=lc_calls))
        elif role == "tool":
            out.append(
                ToolMessage(
                    content=content,
                    name=item.get("tool_name") or item.get("name") or "",
                    tool_call_id=item.get("tool_call_id") or str(uuid4()),
                )
            )
        else:
            out.append(ChatMessage(role=role, content=content))
    return out


@dataclass
class OllamaClient:
    """Chat completion against an Ollama server via LangChain's `ChatOllama`.

    `keep_alive` holds the weights resident between calls, so a slow run does not
    pay the load cost again after every idle stretch.
    """

    model: str
    base_url: str = DEFAULT_BASE_URL
    num_ctx: int = 8192
    temperature: float = 0.0
    seed: int = 7
    timeout: float = 300.0
    keep_alive: str = "30m"
    retries: int = 2
    # Left unset for models without a thinking mode, because Ollama rejects the
    # key for them.
    think: bool | None = None

    @property
    def name(self) -> str:
        return f"ollama:{self.model}"

    def _headers(self) -> dict[str, str]:
        # A free ngrok tunnel answers browser-looking requests with an HTML
        # interstitial instead of the API, which would surface as a JSON decode
        # error against a server that is in fact healthy. We also send
        # Connection: close so ngrok tunnels do not drop stale keep-alive sockets.
        return {
            "Content-Type": "application/json",
            "ngrok-skip-browser-warning": "true",
            "Connection": "close",
        }

    def chat_model(
        self,
        *,
        schema: dict | None = None,
        temperature: float | None = None,
        seed: int | None = None,
    ) -> PrDetectChatOllama:
        """Build a `PrDetectChatOllama` instance for this client's configuration."""
        return PrDetectChatOllama(
            model=self.model,
            base_url=self.base_url.rstrip("/"),
            num_ctx=self.num_ctx,
            temperature=self.temperature if temperature is None else temperature,
            seed=self.seed if seed is None else seed,
            keep_alive=self.keep_alive,
            reasoning=self.think,
            format=schema,
            client_kwargs={
                "timeout": self.timeout,
                "headers": self._headers(),
            },
        )

    def _payload(self, system: str, user: str, schema: dict) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "format": schema,
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": self.temperature,
                "seed": self.seed,
                "num_ctx": self.num_ctx,
            },
        }
        if self.think is not None:
            payload["think"] = self.think
        return payload

    def complete(
        self,
        system: str,
        user: str,
        schema: dict,
        config: RunnableConfig | None = None,
    ) -> Response:
        llm = self.chat_model(schema=schema)
        messages = [SystemMessage(content=system), HumanMessage(content=user)]
        last = ""
        for attempt in range(self.retries + 1):
            started = time.monotonic()
            try:
                ai_msg = llm.invoke(messages, config=config)
            except ollama_sdk.ResponseError as error:
                last = f"HTTPError {error.status_code}: {str(error)[:500]}"
                if attempt < self.retries:
                    time.sleep(2 ** attempt)
                continue
            except (httpx.HTTPError, ConnectionError, TimeoutError, json.JSONDecodeError, OSError, ValueError) as error:
                last = f"{type(error).__name__}: {error}"
                if attempt < self.retries:
                    time.sleep(2 ** attempt)
                continue

            meta = dict(ai_msg.response_metadata or {})
            usage = dict(ai_msg.usage_metadata or {})
            thinking = (
                ai_msg.additional_kwargs.get("reasoning_content")
                or meta.get("thinking")
                or ""
            )
            prompt_tokens = int(meta.get("prompt_eval_count") or usage.get("input_tokens") or 0)
            completion_tokens = int(meta.get("eval_count") or usage.get("output_tokens") or 0)
            text = ai_msg.content if isinstance(ai_msg.content, str) else json.dumps(ai_msg.content)
            raw = {
                **meta,
                "message": {
                    "role": "assistant",
                    "content": text,
                    **({"thinking": thinking} if thinking else {}),
                },
            }
            return Response(
                text=text,
                thinking=str(thinking),
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                duration_ms=int((time.monotonic() - started) * 1000),
                raw=raw,
            )
        return Response(text="", error=last)

    def chat(
        self,
        messages: Sequence[dict[str, Any] | BaseMessage],
        tools: list | None = None,
        schema: dict | None = None,
        temperature: float | None = None,
        seed: int | None = None,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        """One turn of a conversation via `ChatOllama`, with tools offered or a schema imposed."""
        llm: Any = self.chat_model(schema=schema, temperature=temperature, seed=seed)
        if tools:
            llm = llm.bind_tools(tools)
        lc_messages = to_langchain_messages(messages)
        last = ""
        for attempt in range(self.retries + 1):
            try:
                ai_msg: AIMessage = llm.invoke(lc_messages, config=config)
            except ollama_sdk.ResponseError as error:
                body = str(error)[:500]
                last = f"HTTPError {error.status_code}: {body}"
                if attempt < self.retries:
                    time.sleep(2 ** attempt)
                continue
            except (httpx.HTTPError, ConnectionError, TimeoutError, json.JSONDecodeError, OSError, ValueError) as error:
                last = f"{type(error).__name__}: {error}"
                if attempt < self.retries:
                    time.sleep(2 ** attempt)
                continue

            meta = dict(ai_msg.response_metadata or {})
            text = ai_msg.content if isinstance(ai_msg.content, str) else json.dumps(ai_msg.content)
            thinking = (
                ai_msg.additional_kwargs.get("reasoning_content")
                or meta.get("thinking")
                or ""
            )
            msg_dict: dict[str, Any] = {"role": "assistant", "content": text}
            if thinking:
                msg_dict["thinking"] = thinking
            if ai_msg.tool_calls:
                msg_dict["tool_calls"] = [
                    {
                        "id": tc.get("id") or str(uuid4()),
                        "function": {
                            "name": tc["name"],
                            "arguments": tc.get("args") or {},
                        },
                    }
                    for tc in ai_msg.tool_calls
                ]
            return {**meta, "message": msg_dict}
        return {"error": last}

    def _tags(self, timeout: float = 30.0) -> dict[str, Any]:
        last_err: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                llm = self.chat_model()
                assert llm._client is not None
                return llm._client._request_raw("GET", "/api/tags", timeout=timeout).json()
            except Exception as error:
                last_err = error
                if attempt < self.retries:
                    time.sleep(1.0)
        raise last_err or RuntimeError("failed to fetch /api/tags")

    def build(self) -> str:
        """The served model's digest and quantization, or "" if unknown.

        A resumed run must not stitch answers from two different builds of a
        model; the digest is what makes that checkable.
        """
        try:
            document = self._tags(timeout=30.0)
        except Exception:
            return ""
        for entry in document.get("models", []):
            if entry.get("name") == self.model or entry.get("name", "").startswith(f"{self.model}:"):
                details = entry.get("details", {})
                return f"{entry.get('digest', '')[:16]}/{details.get('quantization_level', '?')}"
        return ""

    def health(self) -> str:
        """`""` when the server has the model; otherwise why not, so a typo fails before the run."""
        try:
            document = self._tags(timeout=30.0)
        except Exception as error:
            return f"unreachable: {type(error).__name__}: {error}"
        names = [entry.get("name", "") for entry in document.get("models", [])]
        if not any(name == self.model or name.startswith(f"{self.model}:") for name in names):
            return f"server is up but has no model {self.model!r}; available: {', '.join(names) or 'none'}"
        return ""


@dataclass
class SilentStub:
    """Reports nothing."""

    name: str = "stub:silent"

    def complete(
        self,
        system: str,
        user: str,
        schema: dict,
        config: RunnableConfig | None = None,
    ) -> Response:
        return Response(text=contract.render([]))


STUBS = {"silent": SilentStub}
