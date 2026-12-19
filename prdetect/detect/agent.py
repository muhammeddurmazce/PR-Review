"""Read-only tools over one pull request's repository, and the LangGraph loop that lets a model use them.

The verifier is shown a few lines around a claim, and whether the claim holds
often depends on code outside them: a caller, a definition in an unchanged file,
the file as it was before the change. So it gets tools -- read a file at the pull
request, read it before the change, find a definition or its uses, search for
text, list files -- and a budget of calls.

The repository is the case itself, changed and unchanged files together, and the
revision before the change is rebuilt by reversing the diff onto it, so nothing
needs git.
"""
from __future__ import annotations

import ast
import inspect
import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence, TypedDict

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from prdetect.cases import Case

MAX_LINES = 120
MAX_HITS = 40

TOOLS = [
    {"type": "function", "function": {"name": name, "description": text, "parameters": {
        "type": "object", "properties": props, "required": required}}}
    for name, text, props, required in (
        ("read_file", "Read a file as this pull request leaves it, with line numbers.",
         {"path": {"type": "string"}, "start": {"type": "integer"}, "end": {"type": "integer"}}, ["path"]),
        ("read_base", "Read a file as it was before this pull request.",
         {"path": {"type": "string"}, "start": {"type": "integer"}, "end": {"type": "integer"}}, ["path"]),
        ("find_definition", "Where a function, class or module-level name is defined.",
         {"name": {"type": "string"}}, ["name"]),
        ("find_usages", "Where a name is used in the repository.", {"name": {"type": "string"}}, ["name"]),
        ("search", "Lines containing a piece of text.", {"text": {"type": "string"}}, ["text"]),
        ("list_files", "Files whose path starts with a prefix.", {"prefix": {"type": "string"}}, []),
    )
]

_HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")


class _ReadFileArgs(BaseModel):
    path: str = Field(description="Repository-relative file path.")
    start: int | None = Field(default=None, description="First line number (1-based).")
    end: int | None = Field(default=None, description="Last line number (1-based).")


class _NameArgs(BaseModel):
    name: str = Field(description="Function, class, attribute or module-level symbol name.")


class _SearchArgs(BaseModel):
    text: str = Field(description="Substring to search for across repository files.")


class _ListFilesArgs(BaseModel):
    prefix: str = Field(default="", description="Optional path prefix filter.")


def base_revision(case: Case) -> dict[str, str]:
    """Every file as it was before the change: the diff reversed onto head."""
    head = {**case.context_files, **case.head_files}
    files: dict[str, list] = {}
    old_path = new_path = None
    current = None
    for line in case.diff.split("\n"):
        if line.startswith("diff --git "):
            old_path = new_path = None
            current = None
            continue
        if line.startswith("--- "):
            old_path = None if line[4:].strip() == "/dev/null" else line[4:].strip().removeprefix("a/")
            continue
        if line.startswith("+++ "):
            new_path = None if line[4:].strip() == "/dev/null" else line[4:].strip().removeprefix("b/")
            files[new_path or old_path] = [old_path, new_path, []]
            continue
        match = _HUNK.match(line)
        if match and (new_path or old_path):
            current = (int(match.group(1)), [], [])
            files[new_path or old_path][2].append(current)
            continue
        if current is None or line.startswith("\\"):
            continue
        if line.startswith("+"):
            current[2].append(line[1:])
        elif line.startswith("-"):
            current[1].append(line[1:])
        elif line.startswith(" ") or line == "":
            current[1].append(line[1:])
            current[2].append(line[1:])
    base = dict(head)
    for key, (old, new, hunks) in files.items():
        if new is None:          # deleted by the change
            base[old] = "\n".join(l for _, o, _ in hunks for l in o)
            continue
        if old is None:          # added by the change
            base.pop(new, None)
            continue
        rows, out, at = head.get(new, "").split("\n"), [], 1
        for start, o, n in hunks:
            start = max(start, 1)
            out += rows[at - 1:start - 1] + o
            at = start + len(n)
        base.pop(new, None)
        base[old] = "\n".join(out + rows[at - 1:])
    return base


@dataclass
class Workspace:
    """Read-only views of one pull request's repository."""

    case: Case
    head: dict[str, str] = field(init=False)
    base: dict[str, str] = field(init=False)

    def __post_init__(self) -> None:
        self.head = {**self.case.context_files, **self.case.head_files}
        self.base = base_revision(self.case)

    @staticmethod
    def _clip(rows: Sequence[str]) -> str:
        if len(rows) > MAX_HITS:
            rows = list(rows[:MAX_HITS]) + [f"... {len(rows) - MAX_HITS} more not shown"]
        return "\n".join(rows) if rows else "(nothing found)"

    def _read(self, files: dict[str, str], path: str, start: int | None, end: int | None,
              marks: bool) -> str:
        path = str(path).strip().removeprefix("./")
        if path not in files:
            near = [f for f in files if f.endswith(path.split("/")[-1])][:5]
            return f"no such file: {path}" + (f"; did you mean {', '.join(near)}?" if near else "")
        rows = files[path].split("\n")
        lo = max(1, int(start or 1))
        hi = min(len(rows), int(end or lo + MAX_LINES - 1), lo + MAX_LINES - 1)
        added = self.case.added_lines.get(path, frozenset()) if marks else frozenset()
        body = [f"{n:5d} {'+' if n in added else ' '} | {rows[n - 1]}" for n in range(lo, hi + 1)]
        tail = [f"... file continues to line {len(rows)}"] if hi < len(rows) else []
        return "\n".join([f"{path} lines {lo}-{hi} of {len(rows)}"] + body + tail)

    def read_file(self, path: str, start: int | None = None, end: int | None = None) -> str:
        return self._read(self.head, path, start, end, marks=True)

    def read_base(self, path: str, start: int | None = None, end: int | None = None) -> str:
        if str(path).strip().removeprefix("./") not in self.base:
            return f"{path} did not exist before this pull request"
        return self._read(self.base, path, start, end, marks=False)

    def _trees(self):
        for filename, source in sorted(self.head.items()):
            if not filename.endswith(".py"):
                continue
            try:
                yield filename, source.split("\n"), ast.parse(source)
            except (SyntaxError, ValueError):
                continue

    def find_definition(self, name: str) -> str:
        hits = []
        for filename, rows, tree in self._trees():
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == name:
                    hits.append(f"{filename}:{node.lineno}: {rows[node.lineno - 1].strip()}")
                elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    if any(isinstance(t, ast.Name) and t.id == name for t in targets) and node.col_offset == 0:
                        hits.append(f"{filename}:{node.lineno}: {rows[node.lineno - 1].strip()}")
        return self._clip(hits)

    def find_usages(self, name: str) -> str:
        hits = []
        for filename, rows, tree in self._trees():
            seen = set()
            for node in ast.walk(tree):
                used = ((isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, ast.Load))
                        or (isinstance(node, ast.Attribute) and node.attr == name))
                if used and node.lineno not in seen:
                    seen.add(node.lineno)
                    hits.append(f"{filename}:{node.lineno}: {rows[node.lineno - 1].strip()}")
        return self._clip(hits)

    def search(self, text: str) -> str:
        hits = [f"{f}:{n}: {row.strip()}" for f, source in sorted(self.head.items())
                for n, row in enumerate(source.split("\n"), start=1) if text and text in row]
        return self._clip(hits)

    def list_files(self, prefix: str = "") -> str:
        return self._clip([f for f in sorted(self.head) if f.startswith(str(prefix or ""))])

    def langchain_tools(self) -> list[StructuredTool]:
        """Expose the workspace operations as LangChain `StructuredTool` instances."""
        return [
            StructuredTool.from_function(
                func=self.read_file,
                name="read_file",
                description="Read a file as this pull request leaves it, with line numbers.",
                args_schema=_ReadFileArgs,
            ),
            StructuredTool.from_function(
                func=self.read_base,
                name="read_base",
                description="Read a file as it was before this pull request.",
                args_schema=_ReadFileArgs,
            ),
            StructuredTool.from_function(
                func=self.find_definition,
                name="find_definition",
                description="Where a function, class or module-level name is defined.",
                args_schema=_NameArgs,
            ),
            StructuredTool.from_function(
                func=self.find_usages,
                name="find_usages",
                description="Where a name is used in the repository.",
                args_schema=_NameArgs,
            ),
            StructuredTool.from_function(
                func=self.search,
                name="search",
                description="Lines containing a piece of text.",
                args_schema=_SearchArgs,
            ),
            StructuredTool.from_function(
                func=self.list_files,
                name="list_files",
                description="Files whose path starts with a prefix.",
                args_schema=_ListFilesArgs,
            ),
        ]

    def call(
        self,
        name: str,
        arguments: dict[str, Any],
        config: RunnableConfig | None = None,
    ) -> str:
        handler: Callable[..., str] | None = {
            "read_file": self.read_file, "read_base": self.read_base, "find_definition": self.find_definition,
            "find_usages": self.find_usages, "search": self.search, "list_files": self.list_files,
        }.get(name)
        if handler is None:
            return f"unknown tool {name!r}"
        clean_args = {k: v for k, v in (arguments or {}).items()}
        try:
            # Verify argument bindings against the underlying method first so bad
            # arguments produce the exact diagnostic string.
            inspect.signature(handler).bind(**clean_args)
        except TypeError as error:
            return f"bad arguments for {name}: {error}"

        if config and config.get("callbacks"):
            tool_map = {tool.name: tool for tool in self.langchain_tools()}
            if name in tool_map:
                try:
                    return str(tool_map[name].invoke(clean_args, config=config))
                except Exception as error:
                    return f"bad arguments for {name}: {error}"
        try:
            return handler(**clean_args)
        except TypeError as error:
            return f"bad arguments for {name}: {error}"


def _invoke_chat(
    chat: Callable[..., dict],
    messages: list[dict],
    *,
    tools: list | None = None,
    schema: dict | None = None,
    temperature: float | None = None,
    seed: int | None = None,
    config: RunnableConfig | None = None,
) -> dict:
    """Invoke `chat` passing optional sampling and LangChain `RunnableConfig` when supported."""
    kwargs: dict[str, Any] = {}
    if tools is not None:
        kwargs["tools"] = tools
    if schema is not None:
        kwargs["schema"] = schema
    if temperature is not None:
        kwargs["temperature"] = temperature
    if seed is not None:
        kwargs["seed"] = seed

    if config is not None:
        try:
            sig = inspect.signature(chat)
            accepts_config = (
                "config" in sig.parameters
                or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            )
        except (TypeError, ValueError):
            accepts_config = False
        if accepts_config:
            kwargs["config"] = config

    return chat(messages, **kwargs)


def _turn(
    chat: Callable[..., dict],
    messages: list[dict],
    transcript: list[dict],
    config: RunnableConfig | None = None,
) -> dict:
    """One tool-offering turn, resampled once if the model wrote a tool call the server could not parse.

    At temperature 0 the same prompt breaks the same way every time, so the
    resample uses a small temperature, and it is recorded in the transcript.
    """
    reply = _invoke_chat(chat, messages, tools=TOOLS, config=config)
    error = str(reply.get("error") or "")
    if "XML syntax" in error or "HTTPError 500" in error:
        transcript.append({"resampled": error[:200]})
        reply = _invoke_chat(chat, messages, tools=TOOLS, temperature=0.3, seed=11, config=config)
    return reply


class _ReviewState(TypedDict):
    messages: list[dict[str, Any]]
    transcript: list[dict[str, Any]]
    calls: int
    asked: set[str]
    pending_tool_calls: list[dict[str, Any]]
    done_looking: bool
    answer: str


def review(
    chat: Callable[..., dict],
    system: str,
    user: str,
    workspace: Workspace,
    schema: dict,
    max_calls: int,
    guide: str,
    final_ask: str,
    config: RunnableConfig | None = None,
) -> tuple[str, list[dict], int]:
    """Look with the tools via a LangGraph `StateGraph`, then answer under `schema`.

    Returns `(answer text, transcript, tool calls made)`.
    """

    def agent_turn(state: _ReviewState, config: RunnableConfig) -> dict[str, Any]:
        messages = list(state["messages"])
        transcript = list(state["transcript"])
        reply = _turn(chat, messages, transcript, config=config)
        message = reply.get("message") or {}
        tool_calls = message.get("tool_calls") or []
        if reply.get("error") or not tool_calls:
            transcript.append({"assistant": message.get("content", ""), "error": reply.get("error", "")})
            return {
                "messages": messages,
                "transcript": transcript,
                "pending_tool_calls": [],
                "done_looking": True,
            }
        messages.append({
            "role": "assistant",
            "content": message.get("content", ""),
            "tool_calls": tool_calls,
        })
        return {
            "messages": messages,
            "transcript": transcript,
            "pending_tool_calls": list(tool_calls),
            "done_looking": False,
        }

    def execute_tools(state: _ReviewState, config: RunnableConfig) -> dict[str, Any]:
        messages = list(state["messages"])
        transcript = list(state["transcript"])
        calls = state["calls"]
        asked = set(state["asked"])
        for tool_call in state["pending_tool_calls"][: max_calls - calls]:
            function = tool_call.get("function") or {}
            arguments = function.get("arguments") or {}
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    arguments = {}
            name = function.get("name", "")
            signature = json.dumps([name, arguments], sort_keys=True, default=str)
            if signature in asked:
                # A repeated call would return what is already above it.
                result = "You already made this exact call; its result is above. Do not repeat it."
            else:
                asked.add(signature)
                result = workspace.call(name, arguments, config=config)
            messages.append({
                "role": "tool",
                "content": result,
                "tool_name": name,
                "tool_call_id": tool_call.get("id", ""),
            })
            transcript.append({
                "tool": name,
                "arguments": arguments,
                "result": result[:600],
            })
            calls += 1
        return {
            "messages": messages,
            "transcript": transcript,
            "calls": calls,
            "asked": asked,
            "pending_tool_calls": [],
        }

    def final_answer(state: _ReviewState, config: RunnableConfig) -> dict[str, Any]:
        messages = list(state["messages"])
        transcript = list(state["transcript"])
        messages.append({"role": "user", "content": final_ask})
        final = _invoke_chat(chat, messages, schema=schema, config=config)
        content = (final.get("message") or {}).get("content", "")
        transcript.append({"final": content, "error": final.get("error", "")})
        return {
            "messages": messages,
            "transcript": transcript,
            "answer": content,
        }

    def after_agent(state: _ReviewState) -> str:
        return "final_answer" if state["done_looking"] else "execute_tools"

    def after_tools(state: _ReviewState) -> str:
        return "agent_turn" if state["calls"] < max_calls else "final_answer"

    workflow = StateGraph(_ReviewState)
    workflow.add_node("agent_turn", agent_turn)
    workflow.add_node("execute_tools", execute_tools)
    workflow.add_node("final_answer", final_answer)
    if max_calls > 0:
        workflow.add_edge(START, "agent_turn")
        workflow.add_conditional_edges("agent_turn", after_agent)
        workflow.add_conditional_edges("execute_tools", after_tools)
    else:
        workflow.add_edge(START, "final_answer")
    workflow.add_edge("final_answer", END)

    app = workflow.compile().with_config({"run_name": "verifier_agent"})
    initial_state: _ReviewState = {
        "messages": [
            {"role": "system", "content": system + guide},
            {"role": "user", "content": user},
        ],
        "transcript": [],
        "calls": 0,
        "asked": set(),
        "pending_tool_calls": [],
        "done_looking": False,
        "answer": "",
    }
    final_state = app.invoke(initial_state, config=config)
    return final_state["answer"], final_state["transcript"], final_state["calls"]
