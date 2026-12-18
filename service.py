"""The Postmortem service: route commands, draft and check reports, save, apply, list."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from .apply import apply_rule
from .report import (
    DRAFT_INSTRUCTIONS,
    REPORT_SCHEMA,
    REPAIR_INSTRUCTIONS,
    SYSTEM_PROMPT,
    ValidationResult,
    _format_when_short,
    parse_json_object,
    render_markdown,
    validate_report,
)
from .store import ReportStore
from .transcript import (
    MIN_ROWS,
    Owner,
    TranscriptGateway,
    build_packet,
    owner_from_source,
    owner_text,
    render_transcript_input,
)

HELP_TEXT = """\
/postmortem - a blameless incident report from a Hermes session

/postmortem              report on this session
/postmortem last         report on the most recently active session in this chat
/postmortem <id>         report on a session in this chat (any unambiguous prefix)
/postmortem sessions     recent sessions in this chat, with their ids
/postmortem list         saved reports
/postmortem show <n>     reprint report n
/postmortem apply <n>    save report n's rule to memory (only after you read it)
/postmortem forget <n>   delete report n's files (memory is never changed)
/postmortem help         this text

Every claim in a report points at a real transcript line, like [L12], and every quote is
checked against that line before the report is saved. Nothing touches memory until you
type `/postmortem apply <n>`."""


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _format_ts(value: Any) -> str:
    if value is None:
        return "unknown time"
    try:
        moment = datetime.fromtimestamp(float(value)).astimezone()
    except (TypeError, ValueError, OSError, OverflowError):
        return "unknown time"
    return moment.strftime("%Y-%m-%d %H:%M %Z")


class PostmortemService:
    def __init__(
        self,
        ctx: Any,
        *,
        gateway: TranscriptGateway | None = None,
        store: ReportStore | None = None,
        load_store: Any = None,
    ) -> None:
        self.ctx = ctx
        self.gateway = gateway or TranscriptGateway()
        self._store = store
        self.load_store = load_store

    @property
    def store(self) -> ReportStore:
        if self._store is None:
            self._store = ReportStore()
        return self._store

    # ------------------------------------------------------------ command

    def _caller_owner(
        self, *, session_id: str = "", platform: Any = "", source: Any = None, session_key: Any = ""
    ) -> Owner:
        """Who is asking, from the gateway's source/session_key, or from the session row.

        The CLI passes ``source=None``; its only identity is the session record, and
        outside a profile with sessions that is simply unowned.
        """
        if source is not None:
            owner = owner_from_source(source, owner_text(session_key))
            if not owner.empty:
                return owner
        if session_id:
            resolver = getattr(self.gateway, "session_owner", None)
            if callable(resolver):
                try:
                    row_owner = resolver(session_id)
                except Exception:
                    row_owner = None
                if isinstance(row_owner, Owner) and not row_owner.empty:
                    return row_owner
        return Owner(platform=owner_text(platform))

    @staticmethod
    def _report_owner(data: Any, caller: Owner) -> Owner:
        """Owner stored on a report: the session row's identity if it has one, else the caller."""
        session_owner = Owner(
            session_key=owner_text(getattr(data, "session_key", "")),
            user_id=owner_text(getattr(data, "user_id", "")),
            chat_id=owner_text(getattr(data, "chat_id", "")),
            platform=owner_text(getattr(data, "source", "")) or caller.platform,
        )
        if not session_owner.empty:
            return session_owner
        return Owner(
            session_key=caller.session_key,
            user_id=caller.user_id,
            chat_id=caller.chat_id,
            platform=caller.platform or session_owner.platform,
        )

    def command(
        self,
        raw_args: str,
        *,
        session_id: str = "",
        platform: Any = "",
        source: Any = None,
        session_key: Any = "",
    ) -> str:
        parts = (raw_args or "").strip().split()
        owner = self._caller_owner(
            session_id=session_id, platform=platform, source=source, session_key=session_key
        )
        if not parts:
            return self.write_report("", session_id, owner=owner)
        head = parts[0].lower()
        rest = parts[1:]

        if head in ("help", "-h", "--help", "?"):
            return HELP_TEXT
        if head in ("list", "ls"):
            return self.list_reports(owner=owner)
        if head in ("sessions", "recent-sessions"):
            return self.list_sessions(owner=owner)
        if head in ("show", "print", "get"):
            return self.show_report(rest, owner=owner)
        if head == "apply":
            return self.apply_report(rest, owner=owner)
        if head in ("forget", "rm", "delete"):
            return self.forget_report(rest, owner=owner)
        if head in ("last", "latest", "recent", "this", "current"):
            return self.write_report(head, session_id, owner=owner)
        if len(parts) > 1 or any(part in ("show", "apply", "forget") for part in parts):
            return f"I didn't understand `{' '.join(parts)}`.\n\n{HELP_TEXT}"
        return self.write_report(head, session_id, owner=owner)

    def tool(
        self,
        args: dict[str, Any],
        *,
        session_id: str = "",
        platform: Any = "",
        source: Any = None,
        session_key: Any = "",
    ) -> str:
        action = str(args.get("action") or "report").strip().lower()
        owner = self._caller_owner(
            session_id=session_id, platform=platform, source=source, session_key=session_key
        )
        if action in ("apply", "forget"):
            report_id = args.get("report_id")
            command = f"/postmortem {action} {report_id}" if report_id is not None else f"/postmortem {action} <n>"
            return (
                f"The postmortem tool is read-only, so `{action}` didn't run and nothing changed. "
                f"Only the user typing `{command}` can do that."
            )
        if action == "report":
            target = str(args.get("session_id") or "").strip()
            return self.write_report(target or session_id, session_id, owner=owner)
        if action == "list":
            return self.list_reports(owner=owner)
        if action in ("sessions", "list_sessions"):
            return self.list_sessions(owner=owner)
        if action == "show":
            report_id = args.get("report_id")
            if report_id is None:
                return "`report_id` is required for action=show."
            return self.show_report([str(report_id)], owner=owner)
        return (
            f"Unknown action `{action}`. Use report, list or show. "
            "(`/postmortem apply N` and `/postmortem forget N` stay on the command, typed by the user.)"
        )

    # ------------------------------------------------------- write a report

    def write_report(self, token: str, current_session_id: str = "", *, owner: Owner | None = None) -> str:
        owner = owner if owner is not None else Owner()
        lowered = (token or "").strip().lower()
        if lowered in ("", "this", "current", "now"):
            if not current_session_id:
                return (
                    "I don't have a session id for this chat, so I can't tell which session to report on. "
                    "Give me one from `/postmortem sessions`, like `/postmortem <id>`, or `/postmortem last` "
                    "for your most recent session."
                )
            session_id, error = current_session_id, None
        else:
            session_id, error = self.gateway.resolve_session(token, owner=owner)
        if error:
            return error

        data = self.gateway.read_session(session_id)
        if data.error:
            return f"Couldn't read session `{session_id}`: {data.error}. Nothing was saved."

        packet = build_packet(data.rows, rows_total=data.message_count or None)
        if len(packet.lines) < MIN_ROWS:
            return (
                f"Session `{session_id}` has only {len(packet.lines)} usable line(s) of transcript. "
                f"A postmortem needs at least {MIN_ROWS}. Pick a session where more actually happened."
            )

        try:
            draft, model, provider, raw_text = self._ask(DRAFT_INSTRUCTIONS, packet)
        except Exception as exc:
            return (
                f"The model call failed ({type(exc).__name__}: {exc}). "
                f"Nothing was saved for `{session_id}`."
            )
        if draft is None:
            hint = f"\nIt answered: {raw_text[:300]}" if raw_text else ""
            return (
                f"The model didn't return a JSON report for `{session_id}`, so nothing was saved.{hint}"
            )

        checked, repair_used = self._check_with_repair(draft, packet)
        if checked.issues:
            bullets = "\n".join(f"- {issue}" for issue in checked.issues)
            return (
                "I couldn't get a report whose lines point at the real transcript, so nothing was saved.\n"
                f"{bullets}\n\n"
                "Try `/postmortem` again. A session with a clearer failure reads better than a long one."
            )

        record: dict[str, Any] = {
            "id": 0,
            "schema_version": 1,
            "created_at": _now_iso(),
            "session_id": session_id,
            "session_title": data.title or "",
            "session_source": data.source or "",
            "owner": self._report_owner(data, owner).as_dict(),
            "model": model or data.model or "unknown",
            "provider": provider or "",
            "rows_total": data.message_count or len(data.rows),
            "rows_included": len(packet.lines),
            "repair_used": repair_used,
            "report": checked.report,
            "dropped": checked.dropped,
            "notes": checked.notes,
            "rule_applied": None,
        }
        stored = self.store.save(record)
        return render_markdown(stored)

    def _ask(self, instructions: str, packet: Any, *, extra: str = "") -> tuple[dict[str, Any] | None, str, str, str]:
        text = render_transcript_input(packet)
        if extra:
            text = f"{text}\n\n{extra}"
        result = self.ctx.llm.complete_structured(
            instructions=instructions,
            input=[{"type": "text", "text": text}],
            json_schema=REPORT_SCHEMA,
            schema_name="postmortem_report",
            system_prompt=SYSTEM_PROMPT,
            max_tokens=1600,
            temperature=0.2,
            timeout=120.0,
        )
        parsed = getattr(result, "parsed", None)
        raw_text = getattr(result, "text", "") or ""
        if not isinstance(parsed, dict):
            parsed = parse_json_object(raw_text)
        model = str(getattr(result, "model", "") or "")
        provider = str(getattr(result, "provider", "") or "")
        return parsed, model, provider, raw_text

    def _check_with_repair(self, draft: dict[str, Any], packet: Any) -> tuple[ValidationResult, bool]:
        first = validate_report(draft, packet.lines)
        if not first.issues and not first.dropped:
            return first, False

        problems: list[str] = list(first.issues)
        for item in first.dropped:
            problems.append(
                f"timeline item at line {item.get('line')!r} was dropped: {item.get('reason')} "
                f"(quote was: {item.get('quote', '')!r})"
            )
        problems.append("Keep the timeline to at most 8 items.")
        problem_text = "\n".join(f"- {problem}" for problem in problems)
        extra = (
            "Previous draft (JSON):\n"
            + json.dumps(draft, ensure_ascii=False)[:6000]
            + "\n\nProblems:\n"
            + problem_text
        )
        try:
            repaired, _, _, _ = self._ask(REPAIR_INSTRUCTIONS, packet, extra=extra)
        except Exception:
            return first, True
        if repaired is None:
            return first, True
        second = validate_report(repaired, packet.lines)
        if len(second.issues) < len(first.issues):
            return second, True
        if second.issues == first.issues and len(second.dropped) < len(first.dropped):
            return second, True
        return first, True

    # ------------------------------------------------------------- reports

    def list_reports(self, *, owner: Owner | None = None) -> str:
        owner = owner if owner is not None else Owner()
        records, skipped = self.store.list()
        visible = [record for record in records if owner.matches(Owner.from_dict(record.get("owner")))]
        if not visible:
            if skipped:
                return f"You have no readable postmortems ({skipped} unreadable file(s) were skipped)."
            if records:
                return "You have no saved postmortems yet. Run `/postmortem` to write the first one."
            return "No saved postmortems yet. Run `/postmortem` to write the first one."
        lines = ["Saved postmortems (newest first):"]
        badges = {
            "saved": " \u00b7 rule saved to memory",
            "duplicate": " \u00b7 rule already in memory",
            "staged": " \u00b7 rule waiting for approval",
            "failed": " \u00b7 rule not saved",
        }
        for record in sorted(visible, key=lambda entry: int(entry.get("id", 0)), reverse=True):
            report = record.get("report") or {}
            applied = record.get("rule_applied") or {}
            badge = badges.get(applied.get("outcome") or "", "")
            lines.append(
                f"#{record.get('id')} \u00b7 {_format_when_short(record.get('created_at'))} "
                f"\u00b7 {report.get('severity', '?')} \u00b7 {report.get('headline', '(no headline)')}{badge}"
            )
        if skipped:
            lines.append("")
            lines.append(f"Skipped {skipped} unreadable file(s) in the reports folder.")
        lines.append("")
        lines.append("Use `/postmortem show N` to reprint one.")
        return "\n".join(lines)

    def list_sessions(self, *, owner: Owner | None = None) -> str:
        owner = owner if owner is not None else Owner()
        entries = self.gateway.recent_sessions(8, owner=owner)
        if not entries:
            if not owner.empty:
                return "No sessions found for this chat."
            return "No sessions found in this profile."
        lines = ["Recent sessions (newest first):"]
        for entry in entries:
            title = f" \u00b7 {entry.title}" if getattr(entry, "title", "") else ""
            lines.append(
                f"- `{entry.session_id}` \u00b7 {_format_ts(getattr(entry, 'last_active', None))} "
                f"\u00b7 {getattr(entry, 'source', '') or 'unknown'} \u00b7 "
                f"{getattr(entry, 'message_count', 0)} messages{title}"
            )
        lines.append("")
        lines.append("Run `/postmortem <id prefix>` or `/postmortem last`.")
        return "\n".join(lines)

    def show_report(self, rest: list[str], *, owner: Owner | None = None) -> str:
        owner = owner if owner is not None else Owner()
        report_id, error = self._parse_id(rest)
        if error:
            return error
        record = self.store.load(report_id)
        if record is None or not owner.matches(Owner.from_dict(record.get("owner"))):
            return f"No saved postmortem #{report_id}. Try `/postmortem list`."
        return render_markdown(record)

    def apply_report(self, rest: list[str], *, owner: Owner | None = None) -> str:
        owner = owner if owner is not None else Owner()
        report_id, error = self._parse_id(rest)
        if error:
            return error
        record = self.store.load(report_id)
        if record is None or not owner.matches(Owner.from_dict(record.get("owner"))):
            return f"No saved postmortem #{report_id}. Try `/postmortem list`."
        applied = record.get("rule_applied") or {}
        outcome = applied.get("outcome")
        rule_text = str((record.get("report") or {}).get("rule", {}).get("text") or "").strip()
        if outcome in ("saved", "duplicate"):
            return (
                f"The rule from postmortem #{report_id} is already in memory, so I won't add it twice:\n"
                f"> {rule_text}"
            )
        if outcome == "staged":
            pending = applied.get("pending_id") or "?"
            return (
                f"The rule from postmortem #{report_id} is already waiting for memory approval "
                f"(pending id {pending}). Approve it with `/memory approve {pending}`, or reject it; "
                "I won't send it twice."
            )

        result = apply_rule(self.ctx, rule_text, load_store=self.load_store)
        record["rule_applied"] = {
            "at": _now_iso(),
            "outcome": result.outcome,
            "pending_id": result.pending_id,
            "message": result.message,
        }
        self.store.update(record)

        if result.outcome == "saved":
            return f"Saved this rule to memory:\n> {rule_text}\n\n{result.message}".strip()
        if result.outcome == "duplicate":
            return (
                f"This rule was already in memory, so nothing new was saved:\n> {rule_text}\n\n"
                f"{result.message}"
            ).strip()
        if result.outcome == "staged":
            pending = result.pending_id or "?"
            return (
                f"Hermes held this rule for approval first (pending id {pending}). "
                f"Approve it with `/memory approve {pending}` and it becomes a durable rule:\n"
                f"> {rule_text}\n\n{result.message}"
            ).strip()
        return (
            f"Couldn't save the rule: {result.message}\n"
            f"Postmortem #{report_id} is still saved. Fix the cause, then run "
            f"`/postmortem apply {report_id}` again."
        )

    def forget_report(self, rest: list[str], *, owner: Owner | None = None) -> str:
        owner = owner if owner is not None else Owner()
        report_id, error = self._parse_id(rest)
        if error:
            return error
        record = self.store.load(report_id)
        if record is None or not owner.matches(Owner.from_dict(record.get("owner"))):
            return f"No saved postmortem #{report_id}."
        self.store.delete(report_id)
        applied = record.get("rule_applied") or {}
        note = ""
        if applied.get("outcome") in ("saved", "duplicate"):
            note = " The rule you saved to memory stays in memory; only the report files were deleted."
        return f"Deleted postmortem #{report_id} (its JSON and Markdown files are gone).{note}"

    @staticmethod
    def _parse_id(rest: list[str]) -> tuple[int, str | None]:
        if not rest:
            return 0, "Which postmortem? Give me its number, like `/postmortem show 1`."
        token = rest[0].strip().lstrip("#")
        if not token.isdigit():
            return 0, f"`{token}` isn't a postmortem number. Try `/postmortem list`."
        return int(token), None
