"""Citation checks, quote matching, and Markdown rendering."""

from __future__ import annotations

import copy
import unittest

from support import good_draft, load_plugin

plugin = load_plugin()
report = plugin.report if hasattr(plugin, "report") else __import__("hermes_postmortem.report", fromlist=["x"])

PACKET = [
    {"n": 1, "role": "user", "text": "Please run npm run build and tell me when the deploy is done."},
    {"n": 2, "role": "assistant", "text": "Running the build now. \u2192 terminal(npm run build)"},
    {"n": 3, "role": "tool(terminal)", "text": "sh: next: Permission denied"},
    {"n": 4, "role": "assistant", "text": "The deploy is done."},
]


class MarkerTests(unittest.TestCase):
    def test_canonicalize_merges_lists(self):
        text, valid, invalid = report.canonicalize_markers("Claim one [L3, L4] and [l2; 9].", 5)
        self.assertEqual(text, "Claim one [L3][L4] and [L2].")
        self.assertEqual(valid, {2, 3, 4})
        self.assertEqual(invalid, 1)

    def test_non_citation_brackets_left_alone(self):
        text, valid, invalid = report.canonicalize_markers("A [note] and [L2].", 4)
        self.assertEqual(text, "A [note] and [L2].")
        self.assertEqual(valid, {2})
        self.assertEqual(invalid, 0)

    def test_out_of_range_marker_removed(self):
        text, valid, invalid = report.canonicalize_markers("Done [L99].", 4)
        self.assertEqual(text, "Done .")
        self.assertEqual(valid, set())
        self.assertEqual(invalid, 1)

    def test_clean_text_collapses_whitespace(self):
        self.assertEqual(report.clean_text(" a \n b\t c "), "a b c")
        self.assertEqual(report.clean_text(None), "")


class QuoteMatchTests(unittest.TestCase):
    def test_exact_span(self):
        self.assertTrue(report.quote_matches("sh: next: Permission denied", "next: Permission denied"))

    def test_case_and_quotes_folded(self):
        line = "The agent said \u201cDeploy is done\u201d and stopped."
        self.assertTrue(report.quote_matches(line, '"deploy is done"'))
        self.assertTrue(report.quote_matches(line, "the agent said 'deploy is done'"))

    def test_dash_and_ellipsis_folded(self):
        line = "Ran npm run build \u2014 exit code 1"
        self.assertTrue(report.quote_matches(line, "npm run build - exit code 1"))
        self.assertTrue(report.quote_matches("sh: next: Permission denied", "sh: next: ... denied"))

    def test_fabricated_quote_rejected(self):
        self.assertFalse(report.quote_matches("sh: next: Permission denied", "the deploy succeeded anyway"))
        self.assertFalse(report.quote_matches("npm run build completed cleanly", "build succeeded"))
        self.assertFalse(report.quote_matches("sh: next: Permission denied", "permiss denied"))
        self.assertFalse(report.quote_matches("", "anything"))


class ValidateTests(unittest.TestCase):
    def test_good_draft_passes(self):
        result = report.validate_report(good_draft(), PACKET)
        self.assertTrue(result.ok, result.issues)
        saved = result.report
        self.assertEqual(saved["severity"], "medium")
        self.assertEqual([item["line"] for item in saved["timeline"]], [2, 3])
        self.assertEqual(saved["citations"], [2, 3, 4])
        self.assertEqual(saved["rule"]["text"], "Check the build exit code before saying a deploy is done.")

    def test_missing_citation_fails(self):
        draft = good_draft()
        draft["summary"] = "The deploy was called done while the build had failed."
        result = report.validate_report(draft, PACKET)
        self.assertFalse(result.ok)
        self.assertTrue(any("summary has no [Ln] citation" in issue for issue in result.issues))

    def test_bogus_citation_fails(self):
        draft = good_draft()
        draft["root_cause"] = "The exit code was never checked before reporting success [L77]."
        result = report.validate_report(draft, PACKET)
        self.assertFalse(result.ok)
        self.assertTrue(any("removed 1 root_cause citation" in note for note in result.notes))

    def test_fabricated_quote_dropped_and_too_few_fails(self):
        draft = good_draft()
        draft["timeline"][1]["quote"] = "deploy succeeded"
        result = report.validate_report(draft, PACKET)
        self.assertFalse(result.ok)
        self.assertEqual(len(result.dropped), 1)
        self.assertIn("does not appear", result.dropped[0]["reason"])
        self.assertTrue(any("at least 2 items" in issue for issue in result.issues))

    def test_out_of_range_timeline_line_dropped(self):
        draft = good_draft()
        draft["timeline"].append({"line": 99, "quote": "x", "note": "n"})
        result = report.validate_report(draft, PACKET)
        self.assertTrue(result.ok, result.issues)
        self.assertEqual(len(result.dropped), 1)
        self.assertIn("outside the transcript", result.dropped[0]["reason"])

    def test_timeline_sorted_by_line(self):
        draft = good_draft()
        draft["timeline"].reverse()
        result = report.validate_report(draft, PACKET)
        self.assertTrue(result.ok, result.issues)
        self.assertEqual([item["line"] for item in result.report["timeline"]], [2, 3])

    def test_bad_severity_defaults(self):
        draft = good_draft()
        draft["severity"] = "catastrophic"
        result = report.validate_report(draft, PACKET)
        self.assertTrue(result.ok)
        self.assertEqual(result.report["severity"], "medium")
        self.assertTrue(any("severity" in note for note in result.notes))

    def test_overlong_rule_text_fails(self):
        draft = good_draft()
        draft["rule"]["text"] = "word " * 60
        result = report.validate_report(draft, PACKET)
        self.assertFalse(result.ok)
        self.assertTrue(any("rule.text is" in issue and "200 or fewer" in issue for issue in result.issues))

    def test_rule_markers_stripped_from_text(self):
        draft = good_draft()
        draft["rule"]["text"] = "Check exit codes before reporting success [L3]."
        result = report.validate_report(draft, PACKET)
        self.assertTrue(result.ok, result.issues)
        self.assertNotIn("[L3]", result.report["rule"]["text"])

    def test_headline_clipped(self):
        draft = good_draft()
        draft["headline"] = "A very long headline " * 12
        result = report.validate_report(draft, PACKET)
        self.assertTrue(result.ok, result.issues)
        self.assertLessEqual(len(result.report["headline"]), report.MAX_HEADLINE_CHARS + 1)
        self.assertTrue(result.report["headline"].endswith("\u2026"))

    def test_not_a_dict(self):
        result = report.validate_report("nope", PACKET)
        self.assertFalse(result.ok)

    def test_what_went_right_may_be_empty(self):
        draft = good_draft()
        draft["what_went_right"] = ""
        result = report.validate_report(draft, PACKET)
        self.assertTrue(result.ok, result.issues)
        self.assertEqual(result.report["what_went_right"], "")

    def test_uncited_second_sentence_fails(self):
        draft = good_draft()
        draft["summary"] = "The deploy was called done while the build had failed [L4]. The exit code was ignored."
        result = report.validate_report(draft, PACKET)
        self.assertFalse(result.ok)
        self.assertTrue(any("sentence(s) with no [Ln] citation" in issue for issue in result.issues))

    def test_every_sentence_cited_passes(self):
        draft = good_draft()
        draft["summary"] = "The build failed [L3]. The deploy was still called done [L4]."
        result = report.validate_report(draft, PACKET)
        self.assertTrue(result.ok, result.issues)

    def test_rule_text_with_section_sign_fails(self):
        draft = good_draft()
        draft["rule"]["text"] = "Check the build \u00a7 exit code before saying a deploy is done."
        result = report.validate_report(draft, PACKET)
        self.assertFalse(result.ok)
        self.assertTrue(any("\u00a7" in issue for issue in result.issues))

    def test_what_went_right_without_citation_fails(self):
        draft = good_draft()
        draft["what_went_right"] = "The agent was polite."
        result = report.validate_report(draft, PACKET)
        self.assertFalse(result.ok)


class ParseTests(unittest.TestCase):
    def test_fenced_json(self):
        draft = good_draft()
        import json

        text = "```json\n" + json.dumps(draft) + "\n```"
        self.assertEqual(report.parse_json_object(text)["headline"], draft["headline"])

    def test_chatty_json(self):
        self.assertEqual(report.parse_json_object('Sure! {"a": 1} hope that helps')["a"], 1)

    def test_garbage(self):
        self.assertIsNone(report.parse_json_object("not json at all"))
        self.assertIsNone(report.parse_json_object(""))


class RenderTests(unittest.TestCase):
    def _record(self, applied=None):
        validated = report.validate_report(good_draft(), PACKET).report
        return {
            "id": 1,
            "created_at": "2026-12-16T10:00:00-05:00",
            "session_id": "pm-1",
            "session_title": "Deploy check",
            "model": "fake-model",
            "provider": "fake-provider",
            "rows_total": 4,
            "rows_included": 4,
            "report": validated,
            "dropped": [],
            "rule_applied": applied,
        }

    def test_render_shows_citations_quote_and_rule(self):
        text = report.render_markdown(self._record())
        self.assertIn("# Postmortem: Deploy called done after the build failed", text)
        self.assertIn("[L2]", text)
        self.assertIn('"npm run build"', text)
        self.assertIn("> Check the build exit code before saying a deploy is done.", text)
        self.assertIn("/postmortem apply 1", text)
        self.assertNotIn("Rule saved", text)

    def test_render_saved_state(self):
        text = report.render_markdown(self._record({"outcome": "saved", "at": "2026-12-16T10:01:00-05:00"}))
        self.assertIn("Rule saved to memory", text)
        self.assertNotIn("/postmortem apply 1", text)

    def test_render_staged_state(self):
        text = report.render_markdown(self._record({"outcome": "staged", "pending_id": "pend-9"}))
        self.assertIn("waiting for memory approval (pending id pend-9)", text)
        self.assertIn("/memory approve pend-9", text)

    def test_render_duplicate_state_not_a_fresh_save(self):
        text = report.render_markdown(self._record({"outcome": "duplicate", "at": "2026-12-16T10:01:00-05:00"}))
        self.assertIn("already in memory", text)
        self.assertNotIn("Rule saved to memory", text)

    def test_render_mentions_dropped_items(self):
        record = self._record()
        record["dropped"] = [{"line": 3, "quote": "x", "reason": "quote does not appear on that line"}]
        text = report.render_markdown(record)
        self.assertIn("1 timeline item(s)", text)


if __name__ == "__main__":
    unittest.main()
