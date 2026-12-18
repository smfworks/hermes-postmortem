"""Read-only access to Hermes session transcripts, and the numbered packet builder.

Nothing in this module writes. It uses Hermes' persistence reader (the public,
documented read path) and never opens state.db for writing.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator

MAX_ROWS = 80
MAX_PACKET_CHARS = 40_000
MIN_ROWS = 3
CLIP_TOOL = 500
CLIP_USER = 800
CLIP_ASSISTANT = 800
CLIP_ASSISTANT_WITH_CALLS = 1000
CLIP_SUMMARY = 400
CLIP_SYSTEM = 300
CLIP_TOOL_ARGS = 200
RECENT_LIMIT = 50


@dataclass(frozen=True)
class Owner:
    """Who a session or report belongs to, in Hermes' own session-row terms.

    ``session_key`` is the strongest match (it already folds platform, chat and user);
    ``user_id`` plus ``chat_id`` is the fallback. An owner carrying none of those three
    is "unowned", and an unowned caller only ever matches other unowned rows, so a
    caller without an identity can never read or delete somebody else's reports.
    ``platform`` is informational and never decides a match.
    """

    session_key: str = ""
    user_id: str = ""
    chat_id: str = ""
    platform: str = ""

    @property
    def empty(self) -> bool:
        return not (self.session_key or self.user_id or self.chat_id)

    def matches(self, other: "Owner") -> bool:
        if self.empty or other.empty:
            return self.empty and other.empty
        if self.session_key and other.session_key:
            return self.session_key == other.session_key
        if self.user_id and other.user_id:
            return self.user_id == other.user_id and self.chat_id == other.chat_id
        return False

    def as_dict(self) -> dict[str, str]:
        return {
            "session_key": self.session_key,
            "user_id": self.user_id,
            "chat_id": self.chat_id,
            "platform": self.platform,
        }

    @classmethod
    def from_dict(cls, raw: Any) -> "Owner":
        if not isinstance(raw, dict):
            return cls()
        return cls(
            session_key=owner_text(raw.get("session_key")),
            user_id=owner_text(raw.get("user_id")),
            chat_id=owner_text(raw.get("chat_id")),
            platform=owner_text(raw.get("platform")),
        )


def owner_text(value: Any) -> str:
    if value is None:
        return ""
    value = getattr(value, "value", value)
    return str(value).strip()


def owner_from_record(record: Any) -> Owner:
    """Owner of a stored SessionRecord (empty Owner when the row carries no identity)."""
    if record is None:
        return Owner()
    return Owner(
        session_key=owner_text(getattr(record, "session_key", "")),
        user_id=owner_text(getattr(record, "user_id", "")),
        chat_id=owner_text(getattr(record, "chat_id", "")),
        platform=owner_text(getattr(record, "source", "")),
    )


def owner_from_source(source: Any, session_key: str = "") -> Owner:
    """Owner of the caller, from the SessionSource the gateway passes to a command."""
    if source is None:
        return Owner()
    return Owner(
        session_key=owner_text(session_key) or owner_text(getattr(source, "session_key", "")),
        user_id=owner_text(getattr(source, "user_id", "")),
        chat_id=owner_text(getattr(source, "chat_id", "")),
        platform=owner_text(getattr(source, "platform", "")),
    )


@dataclass
class SessionData:
    session_id: str
    title: str = ""
    source: str = ""
    session_key: str = ""
    user_id: str = ""
    chat_id: str = ""
    model: str = ""
    message_count: int = 0
    rows: list[Any] = field(default_factory=list)
    error: str = ""


@dataclass
class ListedSession:
    """One row of a caller-scoped session listing."""

    session_id: str
    title: str = ""
    source: str = ""
    message_count: int = 0
    last_active: float | None = None


@dataclass
class Packet:
    lines: list[dict[str, Any]] = field(default_factory=list)
    rows_total: int = 0

    @property
    def text(self) -> str:
        return "\n".join(f"[L{line['n']}] {line['role']}: {line['text']}" for line in self.lines)


def collapse(value: Any) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        value = str(value)
    return " ".join(value.split())


def clip(text: str, limit: int) -> str:
    text = collapse(text)
    if len(text) <= limit:
        return text
    cut = text[:limit]
    space = cut.rfind(" ")
    if space > 0:
        cut = cut[:space]
    return cut.rstrip(" ,;:.") + " \u2026"


def _format_tool_calls(tool_calls: Any) -> str:
    if not tool_calls:
        return ""
    pieces: list[str] = []
    for call in tool_calls:
        if isinstance(call, dict):
            function = call.get("function") or {}
            if not isinstance(function, dict):
                function = {}
            name = function.get("name") or call.get("name") or "tool"
            arguments = function.get("arguments")
            if arguments is None:
                arguments = call.get("arguments")
        else:
            name = getattr(call, "name", None) or "tool"
            arguments = getattr(call, "arguments", None)
        if not isinstance(arguments, str):
            try:
                arguments = json.dumps(arguments, ensure_ascii=False, sort_keys=True)
            except (TypeError, ValueError):
                arguments = str(arguments)
        pieces.append(f"{name}({clip(arguments or '{}', CLIP_TOOL_ARGS)})")
    return " \u2192 " + "; ".join(pieces) if pieces else ""


def render_row(row: Any) -> tuple[str, str]:
    """Return (role_label, text) for one transcript row. Empty text means skip the row."""
    role = (getattr(row, "role", "") or "line").strip() or "line"
    content = getattr(row, "content", "")
    if isinstance(content, (dict, list)):
        try:
            content = json.dumps(content, ensure_ascii=False)
        except (TypeError, ValueError):
            content = str(content)
    text = collapse(content or "")

    if getattr(row, "compressed_summary", False):
        return "summary", clip(text, CLIP_SUMMARY)

    if role == "tool":
        name = collapse(getattr(row, "tool_name", "") or "")
        label = f"tool({name})" if name else "tool"
        return label, clip(text, CLIP_TOOL)

    if role == "assistant":
        calls = _format_tool_calls(getattr(row, "tool_calls", None))
        if calls:
            combined = (text + " " + calls).strip()
            return "assistant", clip(combined, CLIP_ASSISTANT_WITH_CALLS)
        return "assistant", clip(text, CLIP_ASSISTANT)

    if role == "system":
        return "system", clip(text, CLIP_SYSTEM)

    if role == "user":
        return "user", clip(text, CLIP_USER)

    return role, clip(text, CLIP_TOOL)


def build_packet(rows: list[Any], *, rows_total: int | None = None) -> Packet:
    """Number the newest usable rows [L1]..[Ln] and cap the packet size."""
    rendered: list[dict[str, str]] = []
    for row in rows:
        label, text = render_row(row)
        if text:
            rendered.append({"role": label, "text": text})
    if len(rendered) > MAX_ROWS:
        rendered = rendered[-MAX_ROWS:]
    while rendered and sum(len(item["text"]) + 16 for item in rendered) > MAX_PACKET_CHARS:
        rendered.pop(0)
    lines = [
        {"n": index + 1, "role": item["role"], "text": item["text"]}
        for index, item in enumerate(rendered)
    ]
    total = rows_total if rows_total is not None else len(rows)
    return Packet(lines=lines, rows_total=int(total or 0))


def render_transcript_input(packet: Packet) -> str:
    """The text block handed to the model: a header plus the numbered lines."""
    header = (
        f"Transcript ({len(packet.lines)} numbered lines, oldest first; long text is clipped "
        "and shown with \u2026):"
    )
    return f"{header}\n{packet.text}"


class TranscriptGateway:
    """Session lookup and transcript reads against the active Hermes profile (read-only)."""

    def __init__(self, profile_dir: Any = None) -> None:
        self._profile_dir = profile_dir

    @contextmanager
    def _open(self) -> Iterator[Any]:
        from persistence_assembly import open_persistence_reader, profile_scope

        target = self._profile_dir or profile_scope().profile_dir
        with open_persistence_reader(target) as store:
            yield store

    def recent_sessions(self, limit: int = 8, *, owner: Owner | None = None) -> list[Any]:
        """Recent sessions, newest first. With ``owner``, only that caller's sessions."""
        limit = max(limit, 1)
        with self._open() as store:
            if owner is not None:
                owned = self._owned_sessions(store, owner, limit)
                if owned is not None:
                    return owned[:limit]
                scan = max(limit, RECENT_LIMIT)
                entries = list(store.sessions.list_recent_sessions(self._query(scan)))
                matched = [entry for entry in entries if owner.matches(self._session_owner(store, entry.session_id))]
                return matched[:limit]
            entries = list(store.sessions.list_recent_sessions(self._query(limit)))
            return entries[:limit]

    @staticmethod
    def _owned_sessions(store: Any, owner: Owner, limit: int) -> list[ListedSession] | None:
        """List the caller's sessions by ``session_key``, hidden-root chains included.

        Bot Mode hides its session chain's root row, and the generic recent browse drops
        a chain whose root is hidden, so the caller's own chat never reached `last`.
        Listing by the caller's session key with ``include_hidden=True`` returns those
        chain tips (Hermes projects a compression chain to its tip). Returns None when
        the caller has no session key; callers then fall back to the recent browse.
        """
        caller_key = owner.session_key
        if not caller_key:
            return None
        from persistence.conversation.sessions import SessionOrder, SessionQuery, SessionWindow

        options: dict[str, Any] = {"session_key": caller_key, "include_hidden": True, "order": SessionOrder.LAST_ACTIVE}
        query = SessionQuery(**options)
        entries = store.sessions.list_sessions(query, SessionWindow(limit=limit), include_preview=False)
        listed: list[ListedSession] = []
        for entry in entries:
            record = entry.session
            if not owner.matches(owner_from_record(record)):
                continue
            # A projected compression chain lists its root row; the active session is the
            # chain's tip, i.e. the last id in the lineage Hermes hands back.
            lineage = tuple(getattr(entry, "lineage_ids", ()) or ())
            active_id = str(lineage[-1]) if lineage else str(getattr(record, "session_id", "") or "")
            listed.append(
                ListedSession(
                    session_id=active_id,
                    title=str(getattr(record, "title", "") or ""),
                    source=str(getattr(record, "source", "") or ""),
                    message_count=int(getattr(record, "message_count", 0) or 0),
                    last_active=getattr(entry, "last_active", None),
                )
            )
        return listed

    @staticmethod
    def _session_owner(store: Any, session_id: str) -> Owner:
        try:
            record = store.sessions.get(session_id)
        except Exception:  # unreadable row: treat as unowned, never as public
            return Owner()
        return owner_from_record(record)

    def session_owner(self, session_id: str) -> Owner:
        """Owner stored on one session row (empty Owner when the row is gone or unowned)."""
        with self._open() as store:
            return self._session_owner(store, session_id)

    @staticmethod
    def _query(limit: int) -> Any:
        from persistence.conversation.sessions import RecentBrowseQuery

        return RecentBrowseQuery(limit=limit)

    def resolve_session(self, token: str, *, owner: Owner | None = None) -> tuple[str | None, str | None]:
        """Return (session_id, error_message) for 'last', an exact id, or a unique prefix.

        With ``owner``, only sessions owned by that caller can be resolved.
        """
        token = (token or "").strip()
        if not token:
            return None, "I need a session id, or `last`."
        with self._open() as store:
            recents: list[Any]
            owned = self._owned_sessions(store, owner, RECENT_LIMIT) if owner is not None else None
            if owned is not None:
                recents = owned
            else:
                recents = list(store.sessions.list_recent_sessions(self._query(RECENT_LIMIT)))
                if owner is not None:
                    recents = [
                        entry for entry in recents if owner.matches(self._session_owner(store, entry.session_id))
                    ]
            lowered = token.lower()
            scope = "in this chat" if owner is not None and not owner.empty else "in this profile"
            if lowered in ("last", "latest", "recent"):
                if not recents:
                    return None, f"No sessions found {scope}."
                return recents[0].session_id, None
            exact = [entry for entry in recents if entry.session_id == token]
            if exact:
                return exact[0].session_id, None
            if len(token) < 4:
                return None, (
                    f"`{token}` is too short to pick a session reliably. "
                    "Give me at least 4 characters of the session id, or try `/postmortem sessions`."
                )
            matches = [entry for entry in recents if entry.session_id.startswith(token)]
            if len(matches) == 1:
                return matches[0].session_id, None
            if len(matches) > 1:
                shown = ", ".join(f"`{entry.session_id}`" for entry in matches[:3])
                return None, (
                    f"`{token}` matches {len(matches)} sessions. Give me more characters, like {shown}."
                )
            try:
                record = store.sessions.get(token)
            except Exception:
                record = None
            if record is not None:
                row_owner = owner_from_record(record)
                if owner is None or owner.matches(row_owner):
                    return getattr(record, "session_id", token), None
                if owner.user_id and row_owner.user_id and owner.user_id == row_owner.user_id:
                    return None, (
                        f"Session `{token}` belongs to another chat of yours, not this one. "
                        "`/postmortem` only reads the sessions of the chat you are in, so run "
                        "`/postmortem` from that chat, or pick one from `/postmortem sessions`."
                    )
            count = len(recents)
            noun = "session" if count == 1 else "sessions"
            return None, (
                f"I looked at the {count} recent {noun} {scope} and found none matching `{token}`. "
                "Try `/postmortem sessions`."
            )

    def read_session(self, session_id: str) -> SessionData:
        from persistence.conversation.messages import TranscriptRead, TranscriptView

        try:
            with self._open() as store:
                record = store.sessions.get(session_id)
                rows = list(
                    store.messages.read_transcript(
                        session_id,
                        TranscriptRead(view=TranscriptView.ACTIVE, limit=MAX_ROWS, latest=True),
                    )
                )
        except Exception as exc:  # unreadable session or database: report, don't raise
            return SessionData(session_id=session_id, error=f"{type(exc).__name__}: {exc}")

        if record is None and not rows:
            return SessionData(session_id=session_id, error="no such session in this profile")
        return SessionData(
            session_id=session_id,
            title=(getattr(record, "title", "") or "").strip() if record is not None else "",
            source=(getattr(record, "source", "") or "") if record is not None else "",
            session_key=(getattr(record, "session_key", "") or "") if record is not None else "",
            user_id=(getattr(record, "user_id", "") or "") if record is not None else "",
            chat_id=(getattr(record, "chat_id", "") or "") if record is not None else "",
            model=(getattr(record, "model", "") or "") if record is not None else "",
            message_count=int(getattr(record, "message_count", 0) or 0) if record is not None else len(rows),
            rows=rows,
        )
