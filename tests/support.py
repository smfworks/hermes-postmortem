"""Shared test helpers: a throwaway HERMES_HOME, plugin loader, fake LLM and context.

Every test process gets its own temporary HERMES_HOME, set before any Hermes module is
imported, so persistence reads and plugin-data writes never touch the live profile.
"""

from __future__ import annotations

import atexit
import importlib.util
import json
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
AGENT_DIR = Path(os.environ.get("HERMES_AGENT_DIR") or (Path.home() / ".hermes" / "hermes-agent"))


def ensure_agent_path() -> None:
    if AGENT_DIR.exists() and str(AGENT_DIR) not in sys.path:
        sys.path.insert(0, str(AGENT_DIR))


def _make_home() -> Path:
    home = Path(tempfile.mkdtemp(prefix="pm-test-home-"))
    os.environ["HERMES_HOME"] = str(home)
    atexit.register(shutil.rmtree, str(home), True)
    return home


HOME_DIR = _make_home()
ensure_agent_path()


def load_plugin():
    """Import this directory as the package ``hermes_postmortem`` (relative imports work)."""
    name = "hermes_postmortem"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "__init__.py", submodule_search_locations=[str(ROOT)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


DEFAULT_MESSAGES: list[dict[str, Any]] = [
    {"role": "user", "content": "Please run npm run build and tell me when the deploy is done."},
    {
        "role": "assistant",
        "content": "Running the build now.",
        "tool_calls": (
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "terminal", "arguments": '{"command": "npm run build"}'},
            },
        ),
    },
    {"role": "tool", "tool_name": "terminal", "tool_call_id": "call_1", "content": "sh: next: Permission denied"},
    {"role": "assistant", "content": "The deploy is done."},
]


def make_session(
    session_id: str,
    messages: list[dict[str, Any]] | None = None,
    *,
    source: str = "test",
    model: str = "fake-model",
    session_key: str = "",
    user_id: str = "",
    chat_id: str = "",
    parent_session_id: Any = None,
    hidden: bool = False,
    end_reason: str = "",
) -> str:
    """Create a session and append messages in the temp state.db."""
    from persistence_assembly import open_persistence, profile_scope
    from persistence.conversation.messages import NewMessage
    from persistence.conversation.sessions import NewSession

    payload = DEFAULT_MESSAGES if messages is None else messages
    with open_persistence(profile_scope()) as writer:
        sid = writer.sessions.create(
            NewSession(
                session_id=session_id,
                source=source,
                model=model,
                session_key=session_key,
                user_id=user_id,
                chat_id=chat_id,
                parent_session_id=parent_session_id,
            )
        )
        for message in payload:
            writer.messages.append(sid, NewMessage(**message))
        if end_reason:
            writer.sessions.end(sid, end_reason)
        if hidden:
            writer.sessions.set_hidden(sid, True)
    return sid


@dataclass
class FakeResult:
    parsed: Any = None
    text: str = ""
    model: str = "fake-model"
    provider: str = "fake-provider"
    usage: Any = None


class FakeLlm:
    """Stand-in for PluginLlm: pops scripted answers (dict, str, FakeResult or Exception)."""

    def __init__(self, results: list[Any] | None = None, *, on_call=None) -> None:
        self.results = list(results or [])
        self.calls: list[dict[str, Any]] = []
        self.on_call = on_call

    def complete_structured(self, **kwargs):
        self.calls.append(kwargs)
        if self.on_call is not None:
            item = self.on_call(len(self.calls) - 1, kwargs)
        elif self.results:
            item = self.results.pop(0)
        else:
            raise AssertionError("FakeLlm ran out of scripted answers")
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, FakeResult):
            return item
        if isinstance(item, dict):
            return FakeResult(parsed=item, text=json.dumps(item))
        if isinstance(item, str):
            return FakeResult(parsed=None, text=item)
        raise AssertionError(f"unexpected FakeLlm item: {item!r}")


class FakeCtx:
    """Just enough of PluginContext for register(), the service and dispatch_tool."""

    def __init__(self, llm_results: list[Any] | None = None, *, tools: dict[str, Any] | None = None, on_call=None) -> None:
        self.llm = FakeLlm(llm_results, on_call=on_call)
        self.tools: dict[str, Any] = {}
        self.commands: dict[str, Any] = {}
        self.tool_calls: list[dict[str, Any]] = []
        self.tool_responses = dict(tools or {})

    def register_tool(self, **kwargs):
        self.tools[kwargs["name"]] = kwargs
        return True

    def register_command(self, name, handler, **kwargs):
        self.commands[name] = dict(kwargs, handler=handler)
        return True

    def dispatch_tool(self, name, args, **kwargs):
        self.tool_calls.append({"name": name, "args": args, "kwargs": kwargs})
        responder = self.tool_responses.get(name)
        if responder is None:
            return json.dumps({"success": False, "error": f"no fake response for {name}"})
        if callable(responder):
            return responder(args, **kwargs)
        return responder


def good_draft() -> dict[str, Any]:
    """A draft that matches DEFAULT_MESSAGES line for line."""
    return {
        "headline": "Deploy called done after the build failed",
        "severity": "medium",
        "summary": "The agent said the deploy was done while the build had failed [L2][L3].",
        "impact": "The user got a wrong status update and lost a retry cycle [L4].",
        "timeline": [
            {"line": 2, "quote": "npm run build", "note": "The build command that failed."},
            {"line": 3, "quote": "Permission denied", "note": "The real error the build printed."},
        ],
        "root_cause": "The exit code was never checked before reporting success [L3][L4].",
        "what_went_right": "The error message named the exact command that failed [L3].",
        "rule": {
            "text": "Check the build exit code before saying a deploy is done.",
            "why": "The failed build was reported as done [L4].",
        },
    }
