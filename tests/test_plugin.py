"""Registration shape and an end-to-end run through the registered handler."""

from __future__ import annotations

import json
import unittest
import unittest.mock
from pathlib import Path

from support import FakeCtx, good_draft, load_plugin, make_session

plugin = load_plugin()
service_mod = __import__("hermes_postmortem.service", fromlist=["x"])
ROOT = Path(__file__).resolve().parents[1]


class RegistrationTests(unittest.TestCase):
    def test_register_wires_tool_and_command(self):
        ctx = FakeCtx([])
        plugin.register(ctx)
        self.assertIn("postmortem", ctx.tools)
        tool = ctx.tools["postmortem"]
        self.assertEqual(tool["toolset"], "postmortem")
        self.assertEqual(tool["schema"]["parameters"]["properties"]["action"]["enum"], ["report", "list", "show"])
        self.assertIn("postmortem", ctx.commands)
        command = ctx.commands["postmortem"]
        self.assertTrue(callable(command["handler"]))
        self.assertEqual(command.get("argument_mode"), "mixed")
        self.assertIn("postmortem", command.get("description", ""))

    def test_plugin_yaml_declares_what_register_registers(self):
        text = (ROOT / "plugin.yaml").read_text(encoding="utf-8")
        self.assertIn("name: hermes-postmortem", text)
        self.assertIn("version: 1.0.0", text)
        self.assertIn("requires_hermes:", text)
        self.assertIn("- postmortem", text)
        self.assertIn("provides_tools:", text)
        lower = text.lower()
        self.assertNotIn("trusted_inbound", lower)

    def test_help_command(self):
        ctx = FakeCtx([])
        plugin.register(ctx)
        out = ctx.commands["postmortem"]["handler"]("help")
        self.assertIn("/postmortem apply <n>", out)
        self.assertIn("/postmortem sessions", out)

    def test_tool_errors_are_contained(self):
        ctx = FakeCtx([])
        plugin.register(ctx)
        handler = ctx.tools["postmortem"]["handler"]

        class Boom:
            def __call__(self, *args, **kwargs):
                raise RuntimeError("boom")

        ctx.llm = Boom()
        out = handler({"action": "report", "session_id": "x"})
        self.assertIn("too short", out)  # resolver rejected the token before any llm call

    def test_tool_unexpected_error_is_returned_not_raised(self):
        ctx = FakeCtx([])
        plugin.register(ctx)
        handler = ctx.tools["postmortem"]["handler"]
        with unittest.mock.patch.object(service_mod.PostmortemService, "tool", side_effect=RuntimeError("kaboom")):
            out = handler({"action": "list"})
        self.assertIn("Postmortem failed: RuntimeError: kaboom", out)
        with unittest.mock.patch.object(service_mod.PostmortemService, "command", side_effect=RuntimeError("kaboom")):
            out = ctx.commands["postmortem"]["handler"]("help")
        self.assertIn("Postmortem failed: RuntimeError: kaboom", out)

    def test_tool_refuses_apply_and_forget(self):
        ctx = FakeCtx([])
        plugin.register(ctx)
        handler = ctx.tools["postmortem"]["handler"]
        for action in ("apply", "forget"):
            out = handler({"action": action, "report_id": 1})
            self.assertIn("read-only", out)
            self.assertIn(f"/postmortem {action} 1", out)
        self.assertEqual(ctx.tool_calls, [])


class EndToEndTests(unittest.TestCase):
    def test_full_flow_through_registered_command(self):
        try:
            session_id = make_session("pm-e2e-001", source="cli", model="model-e2e")
        except Exception as exc:
            raise unittest.SkipTest(f"Hermes persistence unavailable: {type(exc).__name__}: {exc}")

        ctx = FakeCtx([good_draft()])
        plugin.register(ctx)
        handler = ctx.commands["postmortem"]["handler"]

        first = handler("", session_id=session_id)
        self.assertIn("# Postmortem: Deploy called done after the build failed", first)
        self.assertIn("[L2]", first)
        self.assertIn("**[L3]** tool(terminal)", first)
        self.assertIn("/postmortem apply 1", first)
        self.assertIn("Model: fake-model (fake-provider)", first)

        listing = handler("list")
        self.assertIn("#1", listing)
        self.assertIn("Deploy called done after the build failed", listing)

        shown = handler("show 1")
        self.assertIn("Rule to keep", shown)

        ctx.tool_responses["memory"] = json.dumps(
            {"success": True, "staged": True, "pending_id": "pend-e2e", "message": "Needs approval."}
        )
        applied = handler("apply 1")
        self.assertIn("pend-e2e", applied)
        self.assertEqual(ctx.tool_calls[0]["args"]["target"], "memory")
        self.assertIn("Check the build exit code before saying a deploy is done.", ctx.tool_calls[0]["args"]["operations"][0]["content"])

        again = handler("apply 1")
        self.assertIn("already waiting for memory approval", again)
        self.assertEqual(len(ctx.tool_calls), 1)

        forgotten = handler("forget 1")
        self.assertIn("Deleted postmortem #1", forgotten)
        self.assertIn("No saved postmortems yet", handler("list"))


if __name__ == "__main__":
    unittest.main()
