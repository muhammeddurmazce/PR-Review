"""LangChain tools, LangGraph verifier loop, and Langfuse observability wiring."""
from __future__ import annotations

import json
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

from prdetect import observability, paths, settings
from prdetect.detect import agent, contract, ollama, verify
from tests.test_agent import small_case
from tests.test_ollama import FakeOllama, serve


class RecordingCallbackHandler(BaseCallbackHandler):
    """Records LangChain/LangGraph callback events for verification."""

    def __init__(self) -> None:
        self.chains: list[str] = []
        self.llm_starts: int = 0
        self.llm_ends: int = 0
        self.tools: list[tuple[str, str]] = []

    def on_chain_start(self, serialized: dict[str, Any] | None, inputs: dict[str, Any], **kwargs: Any) -> None:
        name = kwargs.get("name") or (serialized or {}).get("name") or ""
        if name:
            self.chains.append(name)

    def on_chat_model_start(self, serialized: dict[str, Any], messages: list[list[Any]], **kwargs: Any) -> None:
        self.llm_starts += 1

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        self.llm_ends += 1

    def on_tool_start(self, serialized: dict[str, Any], input_str: str, **kwargs: Any) -> None:
        name = kwargs.get("name") or (serialized or {}).get("name") or ""
        self.tools.append((name, input_str))


def test_observability_reads_langfuse_keys_from_env_file(tmp_path, monkeypatch):
    env_path = tmp_path / ".env"
    env_path.write_text(
        "LANGFUSE_SECRET_KEY=sk-lf-test\n"
        "LANGFUSE_PUBLIC_KEY=pk-lf-test\n"
        "LANGFUSE_BASE_URL=https://cloud.langfuse.com\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(paths, "ENV_FILE", env_path)
    for key in (settings.LANGFUSE_SECRET_KEY, settings.LANGFUSE_PUBLIC_KEY, settings.LANGFUSE_BASE_URL):
        monkeypatch.delenv(key, raising=False)

    assert observability.is_configured(env_path)
    assert observability.configure_env(env_path)
    cfg = observability.build_config(
        run_name="detect:PR-1",
        session_id="repo:run-1",
        tags=["repo:r", "stage:detect"],
        metadata={"case_id": "PR-1"},
        enabled=False,
        env_file=env_path,
    )
    assert cfg["run_name"] == "detect:PR-1"
    assert cfg["metadata"]["langfuse_session_id"] == "repo:run-1"
    assert cfg["metadata"]["langfuse_trace_name"] == "detect:PR-1"
    assert cfg["metadata"]["langfuse_tags"] == ["repo:r", "stage:detect"]
    assert cfg["metadata"]["case_id"] == "PR-1"


def test_workspace_exposes_structured_langchain_tools():
    w = agent.Workspace(small_case())
    tools = {t.name: t for t in w.langchain_tools()}
    assert set(tools) == {"read_file", "read_base", "find_definition", "find_usages", "search", "list_files"}
    assert "lib.py:1: def charge(total):" in tools["find_definition"].invoke({"name": "charge"})
    assert "    2 + |     return charge(amount)" in tools["read_file"].invoke({"path": "app.py"})


def test_chat_ollama_and_langgraph_emit_callbacks_for_llm_and_tools():
    class ToolThenAnswerOllama(FakeOllama):
        turn = 0

        def do_POST(self) -> None:
            ToolThenAnswerOllama.turn += 1
            _ = self.rfile.read(int(self.headers["Content-Length"]))
            if ToolThenAnswerOllama.turn == 1:
                self._send({
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"function": {"name": "find_definition", "arguments": {"name": "charge"}}}
                        ],
                    },
                    "prompt_eval_count": 50,
                    "eval_count": 10,
                    "done": True,
                })
            elif ToolThenAnswerOllama.turn == 2:
                self._send({
                    "message": {"role": "assistant", "content": "checked"},
                    "prompt_eval_count": 70,
                    "eval_count": 5,
                    "done": True,
                })
            else:
                self._send({
                    "message": {
                        "role": "assistant",
                        "content": json.dumps({
                            "needed": "charge definition",
                            "evidence": [{"file": "lib.py", "line": 1, "quote": "def charge(total):"}],
                            "reason": "verified",
                            "verdict": "established",
                        }),
                    },
                    "prompt_eval_count": 90,
                    "eval_count": 25,
                    "done": True,
                })

    server, url = serve(ToolThenAnswerOllama)
    try:
        client = ollama.OllamaClient(model="test-model", base_url=url)
        recorder = RecordingCallbackHandler()
        cfg = observability.build_config(
            run_name="verify-named:c:app.py:2",
            session_id="repo:v1",
            tags=["stage:verify-named"],
            metadata={"case_id": "c"},
            enabled=False,
            callbacks=[recorder],
        )
        w = agent.Workspace(small_case())
        text, transcript, calls = agent.review(
            client.chat,
            verify.SYSTEM,
            "check claim",
            w,
            verify.SCHEMA,
            max_calls=4,
            guide=verify.GUIDE,
            final_ask=verify.FINAL_ASK,
            config=cfg,
        )
        parsed = verify.parse(text)
        assert calls == 1
        assert verify.settle(parsed, w) == "established"
        assert recorder.llm_starts == 3 and recorder.llm_ends == 3
        assert [t[0] for t in recorder.tools] == ["find_definition"]
        assert "verifier_agent" in recorder.chains or "verify-named:c:app.py:2" in recorder.chains
    finally:
        server.shutdown()
