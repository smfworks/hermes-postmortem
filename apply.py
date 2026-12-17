"""Save an approved rule to Hermes' built-in memory, through the memory tool.

The user typing ``/postmortem apply <n>`` is the approval. The plugin never writes
memory at report time. The write goes through the same ``memory`` tool the agent
uses (schema checks, budgets, dedupe, write-approval gate all stay in core).

A ``store=`` kwarg is passed because the memory tool refuses to run without one
when it is dispatched outside the agent loop. ``load_on_disk_store`` is the helper
core's own memory commands use for that; it is imported lazily and its absence is a
clean error, not a crash. ``hermes plugins validate`` prints a warning about this
private import; it does not fail the check.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable

try:  # resolved at import; tests may pass their own loader instead
    from tools.memory_tool import load_on_disk_store as _default_load_store
except Exception:  # pragma: no cover - only when core's module layout changes
    _default_load_store = None


@dataclass
class ApplyOutcome:
    outcome: str  # "saved" | "duplicate" | "staged" | "failed"
    message: str = ""
    pending_id: str = ""


def apply_rule(
    ctx: Any,
    rule_text: str,
    *,
    load_store: Callable[[], Any] | None = None,
    store: Any = None,
) -> ApplyOutcome:
    """Ask the memory tool to add ``rule_text`` to the agent's memory store."""
    text = " ".join((rule_text or "").split())
    if not text:
        return ApplyOutcome("failed", "the rule text is empty, so nothing was saved")
    if "\u00a7" in text:
        return ApplyOutcome(
            "failed",
            "the rule text contains \u00a7, which Hermes memory uses to separate entries; "
            "take that character out of the rule and apply it again",
        )

    if store is None:
        loader = load_store or _default_load_store
        if loader is None:
            return ApplyOutcome("failed", "this Hermes build has no memory store helper to load")
        try:
            store = loader()
        except Exception as exc:
            return ApplyOutcome("failed", f"could not open the memory store ({type(exc).__name__}: {exc})")

    payload = {
        "target": "memory",
        "operations": [{"action": "add", "content": text}],
    }
    try:
        raw = ctx.dispatch_tool("memory", payload, store=store)
    except Exception as exc:
        return ApplyOutcome("failed", f"the memory tool raised {type(exc).__name__}: {exc}")

    data: Any = raw
    if isinstance(raw, str):
        try:
            data = json.loads(raw)
        except ValueError:
            snippet = " ".join(raw.split())[:240]
            return ApplyOutcome("failed", f"the memory tool answered with text, not JSON: {snippet}")
    if not isinstance(data, dict):
        return ApplyOutcome("failed", "the memory tool returned an unexpected answer")

    if data.get("staged"):
        pending_id = str(data.get("pending_id") or "")
        message = str(data.get("message") or "waiting for memory approval")
        return ApplyOutcome("staged", message, pending_id)

    if data.get("success") is True:
        detail = " ".join(str(data.get("message") or "saved to memory").split())
        lowered = detail.lower()
        if "already exists" in lowered or "no duplicate added" in lowered:
            return ApplyOutcome("duplicate", detail)
        return ApplyOutcome("saved", detail)

    error = data.get("error") or data.get("message") or "the memory tool refused the write"
    return ApplyOutcome("failed", " ".join(str(error).split())[:400])
