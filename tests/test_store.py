"""Report store: ids, atomic saves, corrupt files, delete."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from support import load_plugin

plugin = load_plugin()
store_mod = __import__("hermes_postmortem.store", fromlist=["x"])


def make_record(headline="Headline", rule="Rule text"):
    return {
        "id": 0,
        "schema_version": 1,
        "created_at": "2026-12-16T10:00:00-05:00",
        "session_id": "s1",
        "session_title": "",
        "model": "fake-model",
        "provider": "",
        "rows_total": 4,
        "rows_included": 4,
        "report": {
            "headline": headline,
            "severity": "medium",
            "summary": "It broke [L2].",
            "impact": "Cost time [L3].",
            "timeline": [{"line": 2, "role": "assistant", "quote": "npm run build", "note": "n"}],
            "root_cause": "No check [L3].",
            "what_went_right": "",
            "rule": {"text": rule, "why": "Because [L4]."},
            "citations": [2, 3, 4],
        },
        "dropped": [],
        "notes": [],
        "rule_applied": None,
    }


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="pm-store-"))
        self.addCleanup(shutil.rmtree, str(self.root), True)
        self.store = store_mod.ReportStore(self.root)

    def test_save_allocates_increasing_ids(self):
        first = self.store.save(make_record())
        second = self.store.save(make_record("Other"))
        self.assertEqual(first["id"], 1)
        self.assertEqual(second["id"], 2)

    def test_files_written(self):
        record = self.store.save(make_record())
        json_path = self.root / "reports" / "001.json"
        md_path = self.root / "reports" / "001.md"
        self.assertTrue(json_path.exists())
        self.assertTrue(md_path.exists())
        loaded = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertEqual(loaded["report"]["headline"], record["report"]["headline"])
        markdown = md_path.read_text(encoding="utf-8")
        self.assertIn("# Postmortem: Headline", markdown)
        # The first write renders after the id is assigned, so the footer names report 1.
        self.assertIn("/postmortem apply 1", markdown)
        self.assertIn("_Postmortem #1", markdown)
        self.assertNotIn("apply 0", markdown)
        self.assertEqual(json.loads((self.root / "state.json").read_text())["next_id"], 2)

    def test_ids_are_not_reused_after_delete(self):
        self.store.save(make_record())
        self.store.delete(1)
        again = self.store.save(make_record("Third"))
        self.assertEqual(again["id"], 2)

    def test_load_missing_and_corrupt(self):
        self.assertIsNone(self.store.load(9))
        (self.root / "reports").mkdir(parents=True, exist_ok=True)
        (self.root / "reports" / "005.json").write_text("{not json", encoding="utf-8")
        self.assertIsNone(self.store.load(5))
        records, skipped = self.store.list()
        self.assertEqual(records, [])
        self.assertEqual(skipped, 1)

    def test_list_sorted_and_skips_junk(self):
        self.store.save(make_record("One"))
        self.store.save(make_record("Two"))
        (self.root / "reports" / "notes.txt").write_text("ignore me", encoding="utf-8")
        records, skipped = self.store.list()
        self.assertEqual([r["id"] for r in records], [1, 2])
        self.assertEqual(skipped, 0)

    def test_update_rewrites_markdown(self):
        record = self.store.save(make_record())
        record["rule_applied"] = {"outcome": "saved", "at": "2026-12-16T10:01:00-05:00", "pending_id": "", "message": ""}
        self.store.update(record)
        text = (self.root / "reports" / "001.md").read_text(encoding="utf-8")
        self.assertIn("Rule saved to memory", text)
        self.assertEqual(self.store.load(1)["rule_applied"]["outcome"], "saved")

    def test_delete_reports_result(self):
        self.store.save(make_record())
        self.assertTrue(self.store.delete(1))
        self.assertFalse(self.store.delete(1))
        self.assertIsNone(self.store.load(1))

    def test_concurrent_saves_get_unique_ids(self):
        from concurrent.futures import ThreadPoolExecutor

        def save_one(index: int) -> int:
            saved = store_mod.ReportStore(self.root).save(make_record(f"Concurrent {index}"))
            return int(saved["id"])

        with ThreadPoolExecutor(max_workers=8) as pool:
            ids = list(pool.map(save_one, range(24)))
        self.assertEqual(len(set(ids)), 24)
        self.assertEqual(sorted(ids), list(range(1, 25)))
        records, skipped = self.store.list()
        self.assertEqual(skipped, 0)
        self.assertEqual(sorted(int(r["id"]) for r in records), list(range(1, 25)))
        self.assertFalse((self.root / ".allocate.lock").exists())

    def test_stale_id_lock_is_broken(self):
        import os
        import time

        lock = self.root / ".allocate.lock"
        lock.write_text("stale", encoding="utf-8")
        old = time.time() - 120
        os.utime(lock, (old, old))
        self.assertEqual(self.store.allocate_id(), 1)

    def test_empty_list(self):
        records, skipped = self.store.list()
        self.assertEqual((records, skipped), ([], 0))


if __name__ == "__main__":
    unittest.main()
