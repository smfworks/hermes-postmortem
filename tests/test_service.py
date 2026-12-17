"""Service behaviour with a fake transcript gateway and fake LLM."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from support import FakeCtx, FakeResult, good_draft, load_plugin

plugin = load_plugin()
service_mod = __import__("hermes_postmortem.service", fromlist=["x"])
store_mod = __import__("hermes_postmortem.store", fromlist=["x"])
transcript_mod = __import__("hermes_postmortem.transcript", fromlist=["x"])


def row(role, content="", **extra):
    payload = {"role": role, "content": content, "tool_calls": None, "tool_name": "", "compressed_summary": False}
    payload.update(extra)
    return SimpleNamespace(**payload)


ROWS = [
    row("user", "Please run npm run build and tell me when the deploy is done."),
    row("assistant", "Running the build now.", tool_calls=[{"id": "call_1", "type": "function", "function": {"name": "terminal", "arguments": '{"command": "npm run build"}'}}]),
    row("tool", "sh: next: Permission denied", tool_name="terminal"),
    row("assistant", "The deploy is done."),
]


class FakeGateway:
    def __init__(self, sessions=None, recent=None):
        self.sessions = sessions if sessions is not None else {}
        self.recent = recent or []

    def resolve_session(self, token, *, owner=None):
        token = (token or "").strip()
        if token in self.sessions:
            return token, None
        return None, f"I looked at the recent sessions and found none matching `{token}`."

    def read_session(self, session_id):
        data = self.sessions.get(session_id)
        if data is None:
            return transcript_mod.SessionData(session_id=session_id, error="no such session in this profile")
        return data

    def recent_sessions(self, limit=8, *, owner=None):
        return list(self.recent)[:limit]


def make_data(session_id="sess-1", title="Deploy check", rows=None, count=4, session_key="", user_id="", chat_id=""):
    return transcript_mod.SessionData(
        session_id=session_id,
        title=title,
        source="test",
        session_key=session_key,
        user_id=user_id,
        chat_id=chat_id,
        model="session-model",
        message_count=count or 0,
        rows=rows if rows is not None else ROWS,
    )


class ServiceTestCase(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="pm-service-"))
        self.addCleanup(shutil.rmtree, str(self.root), True)
        self.store = store_mod.ReportStore(self.root)

    def build(self, results=None, sessions=None, tools=None, on_call=None, load_store=None):
        self.gateway = FakeGateway(sessions or {"sess-1": make_data()})
        self.ctx = FakeCtx(results, tools=tools, on_call=on_call)
        self.service = service_mod.PostmortemService(
            self.ctx, gateway=self.gateway, store=self.store, load_store=load_store
        )
        return self.service


class WriteReportTests(ServiceTestCase):
    def test_good_report_saves_and_prints(self):
        self.build([good_draft()])
        out = self.service.write_report("sess-1")
        self.assertIn("# Postmortem: Deploy called done after the build failed", out)
        self.assertIn("[L2]", out)
        self.assertIn("/postmortem apply 1", out)
        records, _ = self.store.list()
        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertEqual(record["session_id"], "sess-1")
        self.assertEqual(record["model"], "fake-model")
        self.assertEqual(record["rows_included"], 4)
        self.assertTrue((self.root / "reports" / "001.md").exists())
        # The saved one-pager carries the allocated id too (not a pre-allocation 0).
        saved_markdown = (self.root / "reports" / "001.md").read_text(encoding="utf-8")
        self.assertIn("/postmortem apply 1", saved_markdown)
        self.assertNotIn("apply 0", saved_markdown)

    def test_current_session_used_when_no_token(self):
        self.build([good_draft()])
        out = self.service.write_report("", "sess-1")
        self.assertIn("# Postmortem:", out)
        self.assertEqual(len(self.store.list()[0]), 1)

    def test_unknown_session_message(self):
        self.build([good_draft()])
        out = self.service.write_report("nope")
        self.assertIn("found none matching `nope`", out)
        self.assertEqual(self.store.list()[0], [])

    def test_too_short_session_refused_without_llm_call(self):
        self.build([good_draft()], sessions={"sess-1": make_data(rows=ROWS[:2], count=2)})
        out = self.service.write_report("sess-1")
        self.assertIn("only 2 usable line(s)", out)
        self.assertEqual(self.ctx.llm.calls, [])
        self.assertEqual(self.store.list()[0], [])

    def test_llm_error_reported_and_nothing_saved(self):
        self.build([RuntimeError("provider down")])
        out = self.service.write_report("sess-1")
        self.assertIn("The model call failed (RuntimeError: provider down)", out)
        self.assertIn("Nothing was saved", out)
        self.assertEqual(self.store.list()[0], [])

    def test_non_json_answer_reported(self):
        self.build(["I think it went fine, no transcript needed."])
        out = self.service.write_report("sess-1")
        self.assertIn("didn't return a JSON report", out)
        self.assertIn("I think it went fine", out)
        self.assertEqual(self.store.list()[0], [])

    def test_draft_and_repair_both_bad_saves_nothing(self):
        bad = good_draft()
        bad["summary"] = "No citation here."
        self.build([bad, bad])
        out = self.service.write_report("sess-1")
        self.assertIn("nothing was saved", out)
        self.assertIn("summary has no [Ln] citation", out)
        self.assertEqual(len(self.ctx.llm.calls), 2)
        self.assertEqual(self.store.list()[0], [])

    def test_repair_rescues_a_bad_quote(self):
        bad = good_draft()
        bad["timeline"][1]["quote"] = "deploy succeeded"
        self.build([bad, good_draft()])
        out = self.service.write_report("sess-1")
        self.assertIn("# Postmortem:", out)
        record = self.store.list()[0][0]
        self.assertTrue(record["repair_used"])
        self.assertEqual(len(self.ctx.llm.calls), 2)
        self.assertIn("Problems:", self.ctx.llm.calls[1]["input"][0]["text"])
        self.assertIn("Previous draft", self.ctx.llm.calls[1]["input"][0]["text"])

    def test_dropped_item_only_triggers_one_repair_then_saves(self):
        draft = good_draft()
        draft["timeline"].append({"line": 99, "quote": "x", "note": "n"})
        self.build([draft, good_draft()])
        out = self.service.write_report("sess-1")
        self.assertIn("# Postmortem:", out)
        record = self.store.list()[0][0]
        self.assertEqual(record["dropped"], [])

    def test_structured_result_text_fallback(self):
        raw = json.dumps(good_draft())
        self.build([FakeResult(parsed=None, text="Sure:\n" + raw)])
        out = self.service.write_report("sess-1")
        self.assertIn("# Postmortem:", out)

    def test_llm_request_uses_plain_input_and_schema(self):
        self.build([good_draft()])
        self.service.write_report("sess-1")
        call = self.ctx.llm.calls[0]
        self.assertIn("json_schema", call)
        self.assertEqual(call["json_schema"]["required"][0], "headline")
        self.assertTrue(call["system_prompt"].startswith("You write short, blameless"))
        text = call["input"][0]["text"]
        self.assertIn("[L3] tool(terminal): sh: next: Permission denied", text)
        self.assertNotIn("provider", call)
        self.assertNotIn("model", call)


class ListShowApplyForgetTests(ServiceTestCase):
    def _seed(self):
        self.build([good_draft()])
        self.service.write_report("sess-1")
        return self.service

    def test_list_empty(self):
        self.build([])
        self.assertIn("No saved postmortems yet", self.service.list_reports())

    def test_list_shows_reports_newest_first(self):
        self._seed()
        self.ctx.llm.results.append(good_draft())
        self.service.write_report("sess-1")
        out = self.service.list_reports()
        self.assertLess(out.find("#2"), out.find("#1"))
        self.assertIn("Deploy called done after the build failed", out)

    def test_show_reprints(self):
        self._seed()
        out = self.service.show_report(["1"])
        self.assertIn("# Postmortem:", out)
        self.assertIn("No saved postmortem #7", self.service.show_report(["7"]))

    def test_show_needs_number(self):
        self._seed()
        self.assertIn("Give me its number", self.service.show_report([]))
        self.assertIn("isn't a postmortem number", self.service.show_report(["abc"]))

    def test_apply_saves_once(self):
        self._seed()
        self.ctx.tool_responses["memory"] = json.dumps({"success": True, "message": "Memory updated."})
        out = self.service.apply_report(["1"])
        self.assertIn("Saved this rule to memory", out)
        self.assertIn("Check the build exit code", out)
        self.assertEqual(len(self.ctx.tool_calls), 1)
        args = self.ctx.tool_calls[0]["args"]
        self.assertEqual(args["target"], "memory")
        self.assertEqual(args["operations"][0]["action"], "add")
        self.assertIn("store", self.ctx.tool_calls[0]["kwargs"])

        again = self.service.apply_report(["1"])
        self.assertIn("already in memory", again)
        self.assertEqual(len(self.ctx.tool_calls), 1)
        self.assertIn("Rule saved to memory", (self.root / "reports" / "001.md").read_text(encoding="utf-8"))

    def test_apply_staged(self):
        self._seed()
        self.ctx.tool_responses["memory"] = {
            "success": True,
            "staged": True,
            "pending_id": "pend-42",
            "message": "Waiting for your approval.",
        }
        out = self.service.apply_report(["1"])
        self.assertIn("pending id pend-42", out)
        self.assertIn("Waiting for your approval.", out)
        again = self.service.apply_report(["1"])
        self.assertIn("already waiting for memory approval (pending id pend-42)", again)
        self.assertEqual(len(self.ctx.tool_calls), 1)

    def test_apply_refused_reports_reason(self):
        self._seed()
        self.ctx.tool_responses["memory"] = json.dumps({"success": False, "error": "memory is full"})
        out = self.service.apply_report(["1"])
        self.assertIn("Couldn't save the rule: memory is full", out)
        self.assertIn("/postmortem apply 1", out)
        record = self.store.load(1)
        self.assertEqual(record["rule_applied"]["outcome"], "failed")

    def test_apply_missing_report(self):
        self._seed()
        self.assertIn("No saved postmortem #8", self.service.apply_report(["8"]))

    def test_apply_with_text_answer_from_tool(self):
        self._seed()
        self.ctx.tool_responses["memory"] = "Error: memory budget exceeded"
        out = self.service.apply_report(["1"])
        self.assertIn("answered with text, not JSON", out)

    def test_apply_staged_reply_names_memory_approve(self):
        self._seed()
        self.ctx.tool_responses["memory"] = {
            "success": True,
            "staged": True,
            "pending_id": "pend-42",
            "message": "Waiting for your approval.",
        }
        out = self.service.apply_report(["1"])
        self.assertIn("/memory approve pend-42", out)
        again = self.service.apply_report(["1"])
        self.assertIn("/memory approve pend-42", again)

    def test_apply_duplicate_reply_is_not_a_fresh_save(self):
        self._seed()
        self.ctx.tool_responses["memory"] = json.dumps(
            {"success": True, "message": "Entry already exists (no duplicate added)."}
        )
        out = self.service.apply_report(["1"])
        self.assertIn("already in memory, so nothing new was saved", out)
        record = self.store.load(1)
        self.assertEqual(record["rule_applied"]["outcome"], "duplicate")
        markdown = (self.root / "reports" / "001.md").read_text(encoding="utf-8")
        self.assertIn("already in memory", markdown)
        forgot = self.service.forget_report(["1"])
        self.assertIn("stays in memory", forgot)

    def test_reports_are_scoped_to_the_caller(self):
        self.build([good_draft()], sessions={"sess-1": make_data(session_key="owner-a-key")})
        self.service.write_report("sess-1")
        other = transcript_mod.Owner(session_key="other-b-key")
        mine = transcript_mod.Owner(session_key="owner-a-key")
        self.assertIn("#1", self.service.list_reports(owner=mine))
        self.assertIn("no saved postmortems yet", self.service.list_reports(owner=other))
        self.assertIn("No saved postmortem #1", self.service.show_report(["1"], owner=other))
        self.assertIn("No saved postmortem #1", self.service.apply_report(["1"], owner=other))
        self.assertIn("No saved postmortem #1", self.service.forget_report(["1"], owner=other))
        self.assertIsNotNone(self.store.load(1))
        self.assertIn("# Postmortem:", self.service.show_report(["1"], owner=mine))

    def test_forget_deletes_and_mentions_memory(self):
        self._seed()
        self.ctx.tool_responses["memory"] = json.dumps({"success": True, "message": "ok"})
        self.service.apply_report(["1"])
        out = self.service.forget_report(["1"])
        self.assertIn("Deleted postmortem #1", out)
        self.assertIn("stays in memory", out)
        self.assertIsNone(self.store.load(1))

    def test_forget_missing(self):
        self._seed()
        self.assertIn("No saved postmortem #3", self.service.forget_report(["3"]))


class RoutingTests(ServiceTestCase):
    def test_help(self):
        self.build([])
        self.assertIn("/postmortem apply <n>", self.service.command("help"))
        self.assertIn("/postmortem apply <n>", self.service.command("?"))

    def test_empty_command_with_no_session_id_asks_instead_of_guessing_last(self):
        self.build([good_draft()])
        out = self.service.command("")
        self.assertIn("don't have a session id for this chat", out)
        self.assertNotIn("found none matching `last`", out)
        self.assertEqual(self.store.list()[0], [])

    def test_unknown_subcommand(self):
        self.build([])
        out = self.service.command("frobnicate now")
        self.assertIn("I didn't understand `frobnicate now`", out)

    def test_routes_list_show_apply(self):
        self.build([good_draft()])
        self.assertIn("# Postmortem:", self.service.command("sess-1", session_id=""))
        self.assertIn("#1", self.service.command("list"))
        self.assertIn("# Postmortem:", self.service.command("show 1"))
        self.assertIn("Couldn't save the rule", self.service.command("apply 1"))

    def test_last_uses_resolver(self):
        self.build([good_draft()], sessions={"sess-1": make_data()})
        out = self.service.command("last")
        self.assertIn("found none matching `last`", out)  # fake gateway has no 'last' branch

    def test_tool_report_and_list(self):
        self.build([good_draft()])
        out = self.service.tool({"action": "report", "session_id": "sess-1"})
        self.assertIn("# Postmortem:", out)
        self.assertIn("#1", self.service.tool({"action": "list"}))
        self.assertIn("`report_id` is required", self.service.tool({"action": "show"}))
        self.assertIn("Unknown action", self.service.tool({"action": "dance"}))

    def test_tool_is_read_only_for_apply_and_forget(self):
        self.build([good_draft()])
        self.service.write_report("sess-1")
        for action in ("apply", "forget"):
            out = self.service.tool({"action": action, "report_id": 1})
            self.assertIn("read-only", out)
            self.assertIn(f"/postmortem {action} 1", out)
        self.assertEqual(self.ctx.tool_calls, [])
        self.assertIsNotNone(self.store.load(1))

    def test_sessions_listing(self):
        recent = [
            SimpleNamespace(session_id="sess-1", title="Deploy check", last_active=1765900000, source="cli", message_count=12),
            SimpleNamespace(session_id="sess-2", title="", last_active=None, source="cron", message_count=3),
        ]
        self.build([], sessions={"sess-1": make_data()})
        self.gateway.recent = recent
        out = self.service.list_sessions()
        self.assertIn("`sess-1`", out)
        self.assertIn("Deploy check", out)
        self.assertIn("`sess-2`", out)


if __name__ == "__main__":
    unittest.main()
