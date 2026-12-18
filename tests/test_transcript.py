"""Transcript packet building (unit) and read-only persistence access (integration)."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from support import make_session, load_plugin

plugin = load_plugin()
transcript = __import__("hermes_postmortem.transcript", fromlist=["x"])


def row(role, content="", **extra):
    payload = {"role": role, "content": content, "tool_calls": None, "tool_name": "", "compressed_summary": False}
    payload.update(extra)
    return SimpleNamespace(**payload)


class PacketUnitTests(unittest.TestCase):
    def test_numbering_and_roles(self):
        rows = [
            row("user", "hello there"),
            row("assistant", "calling a tool", tool_calls=[{"function": {"name": "terminal", "arguments": '{"command": "ls"}'}}]),
            row("tool", "file.txt", tool_name="terminal"),
            row("assistant", "done"),
        ]
        packet = transcript.build_packet(rows, rows_total=4)
        self.assertEqual([line["n"] for line in packet.lines], [1, 2, 3, 4])
        self.assertEqual(packet.lines[1]["role"], "assistant")
        self.assertIn("terminal(", packet.lines[1]["text"])
        self.assertEqual(packet.lines[2]["role"], "tool(terminal)")
        self.assertTrue(packet.text.startswith("[L1] user: hello there"))
        self.assertIn("Transcript (4 numbered lines", transcript.render_transcript_input(packet))

    def test_empty_rows_skipped(self):
        packet = transcript.build_packet([row("user", ""), row("assistant", "   "), row("assistant", "real")])
        self.assertEqual(len(packet.lines), 1)
        self.assertEqual(packet.lines[0]["n"], 1)

    def test_long_text_clipped(self):
        packet = transcript.build_packet([row("tool", "x" * 5000, tool_name="terminal")])
        self.assertLess(len(packet.lines[0]["text"]), 600)
        self.assertTrue(packet.lines[0]["text"].endswith("\u2026"))

    def test_compressed_summary_role(self):
        packet = transcript.build_packet([row("user", "old recap", compressed_summary=True)])
        self.assertEqual(packet.lines[0]["role"], "summary")

    def test_row_cap_keeps_newest(self):
        rows = [row("user", f"message {i}") for i in range(transcript.MAX_ROWS + 15)]
        packet = transcript.build_packet(rows, rows_total=len(rows))
        self.assertEqual(len(packet.lines), transcript.MAX_ROWS)
        self.assertEqual(packet.lines[0]["text"], f"message 15")
        self.assertEqual(packet.rows_total, len(rows))

    def test_char_cap_drops_oldest(self):
        rows = [row("tool", "y" * transcript.CLIP_TOOL, tool_name="terminal") for _ in range(transcript.MAX_ROWS)]
        packet = transcript.build_packet(rows)
        self.assertLess(len(packet.lines), transcript.MAX_ROWS)
        self.assertLessEqual(sum(len(line["text"]) for line in packet.lines), transcript.MAX_PACKET_CHARS)
        self.assertEqual(packet.lines[0]["n"], 1)


class PersistenceIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gateway = transcript.TranscriptGateway()
        try:
            cls.sid_a = make_session("pm-int-aaa", source="cli", model="model-a")
            cls.sid_b = make_session("pm-int-bbb", source="cron", model="model-b")
        except Exception as exc:  # Hermes not importable here: skip loudly, don't silently pass
            raise unittest.SkipTest(f"Hermes persistence unavailable: {type(exc).__name__}: {exc}")

    def test_read_session_returns_rows(self):
        data = self.gateway.read_session(self.sid_a)
        self.assertEqual(data.error, "")
        self.assertGreaterEqual(len(data.rows), 3)
        packet = transcript.build_packet(data.rows, rows_total=data.message_count or None)
        self.assertGreaterEqual(len(packet.lines), 2)
        roles = " ".join(line["role"] for line in packet.lines)
        self.assertIn("user", roles)
        self.assertIn("tool(terminal)", roles)

    def test_resolve_last_returns_most_recent(self):
        session_id, error = self.gateway.resolve_session("last")
        self.assertIsNone(error)
        self.assertEqual(session_id, self.sid_b)

    def test_resolve_prefix_and_short_token(self):
        session_id, error = self.gateway.resolve_session("pm-int-b")
        self.assertIsNone(error)
        self.assertEqual(session_id, self.sid_b)
        _, short_error = self.gateway.resolve_session("pm-")
        self.assertIsNotNone(short_error)

    def test_resolve_ambiguous_prefix(self):
        _, error = self.gateway.resolve_session("pm-int-")
        self.assertIsNotNone(error)
        self.assertIn("matches 2 sessions", error)

    def test_resolve_missing(self):
        _, error = self.gateway.resolve_session("zzzz-not-a-session")
        self.assertIn("found none matching", error)

    def test_read_missing_session_is_an_error_not_a_crash(self):
        data = self.gateway.read_session("zzzz-not-a-session")
        self.assertNotEqual(data.error, "")

    def test_z_owner_filter_scopes_last_and_prefix(self):
        owned = make_session(
            "pm-own-aaa", messages=None, source="gateway", session_key="key-a", user_id="u-a", chat_id="c-a"
        )
        make_session("pm-unowned-bbb", messages=None, source="cli")
        owner = transcript.Owner(session_key="key-a")
        sid, err = self.gateway.resolve_session("last", owner=owner)
        self.assertIsNone(err)
        self.assertEqual(sid, owned)
        sid, err = self.gateway.resolve_session("pm-own", owner=owner)
        self.assertIsNone(err)
        self.assertEqual(sid, owned)
        _, err = self.gateway.resolve_session("pm-unowned-bbb", owner=owner)
        self.assertIsNotNone(err)
        _, err = self.gateway.resolve_session("pm-own-aaa", owner=transcript.Owner())
        self.assertIsNotNone(err)
        ids = [item.session_id for item in self.gateway.recent_sessions(20, owner=owner)]
        self.assertEqual(ids, [owned])

    def test_z_hidden_root_chain_is_listed_and_resolvable_for_its_owner(self):
        # Bot Mode hides its chain's root row. Hermes' recent browse drops a chain whose
        # root is hidden, so an owner without a session-key lookup could never pick its
        # own chat via `last` or the session list.
        hidden_key = "key-hidden"
        root = make_session(
            "pm-hidden-root",
            messages=None,
            source="gateway",
            session_key=hidden_key,
            user_id="u-h",
            chat_id="c-h",
            hidden=True,
            end_reason="compression",
        )
        tip = make_session(
            "pm-hidden-tip",
            messages=None,
            source="gateway",
            session_key=hidden_key,
            user_id="u-h",
            chat_id="c-h",
            parent_session_id=root,
        )
        owner = transcript.Owner(session_key=hidden_key)
        sid, err = self.gateway.resolve_session("last", owner=owner)
        self.assertIsNone(err)
        self.assertEqual(sid, tip)
        ids = [item.session_id for item in self.gateway.recent_sessions(10, owner=owner)]
        self.assertEqual(ids, [tip])

    def test_owner_matches_semantics(self):
        key_owner = transcript.Owner(session_key="key-a")
        self.assertTrue(key_owner.matches(transcript.Owner(session_key="key-a")))
        self.assertFalse(key_owner.matches(transcript.Owner(session_key="key-b")))
        self.assertFalse(key_owner.matches(transcript.Owner()))
        self.assertTrue(transcript.Owner().matches(transcript.Owner()))
        by_chat = transcript.Owner(user_id="u-a", chat_id="c-a")
        self.assertTrue(by_chat.matches(transcript.Owner(user_id="u-a", chat_id="c-a")))
        self.assertFalse(by_chat.matches(transcript.Owner(user_id="u-a", chat_id="c-b")))
        self.assertTrue(transcript.Owner(platform="cli").empty)
        self.assertTrue(transcript.Owner(platform="cli").matches(transcript.Owner(platform="gateway")))

    def test_recent_sessions(self):
        entries = self.gateway.recent_sessions(5)
        self.assertGreaterEqual(len(entries), 2)
        self.assertEqual(entries[0].session_id, self.sid_b)

    def test_zz_cross_chat_id_of_same_user_is_explained_not_hidden(self):
        other = make_session(
            "pm-other-chat-ccc",
            messages=None,
            source="tui",
            session_key="key-a:other-chat",
            user_id="u-a",
            chat_id="c-other",
        )
        owner = transcript.Owner(session_key="key-a", user_id="u-a", chat_id="c-a")
        sid, err = self.gateway.resolve_session(other, owner=owner)
        self.assertIsNone(sid)
        self.assertIn("another chat of yours", err)
        self.assertNotIn("found none matching", err)

        _, missing = self.gateway.resolve_session("zzzz-not-a-session", owner=owner)
        self.assertIn("found none matching", missing)
        self.assertIn("in this chat", missing)

        stranger = make_session(
            "pm-stranger-chat",
            messages=None,
            source="gateway",
            session_key="key-z",
            user_id="u-z",
            chat_id="c-z",
        )
        _, stranger_err = self.gateway.resolve_session(stranger, owner=owner)
        self.assertIn("found none matching", stranger_err)
        self.assertNotIn("another chat of yours", stranger_err)


if __name__ == "__main__":
    unittest.main()
