"""Synthetic, offline regression checks for the public input smoke test."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import test_public_core as core


class PublicInputTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.analysis = self.root / "analysis"
        for source in ("moralchoice", "prompteval", "mtbench"):
            (self.analysis / source).mkdir(parents=True)

    def seed_files(self):
        for path in core.expected_input_files(self.analysis):
            path.write_bytes(b"synthetic presence-only fixture")

    def test_roster_matches_published_counts(self):
        paths = core.expected_input_files(self.analysis)
        self.assertEqual(len(paths), 109)
        self.assertEqual(len(set(paths)), 109)
        for source, count in (("moralchoice", 24), ("prompteval", 84), ("mtbench", 1)):
            self.assertEqual(sum(p.parent.name == source for p in paths), count)

    def test_empty_directories_fail_main_before_looking_at_results(self):
        with patch.object(core, "ROOT", self.root), patch.object(core.pd, "read_csv") as read_csv:
            with self.assertRaisesRegex(AssertionError, "moralchoice"):
                core.main()
        read_csv.assert_not_called()

    def test_complete_presence_passes_even_with_extra_files(self):
        self.seed_files()
        (self.analysis / "moralchoice" / "_sample.csv").write_bytes(b"extra")
        core.require_inputs(self.analysis)

    def test_missing_file_from_each_source_fails(self):
        self.seed_files()
        paths = core.expected_input_files(self.analysis)
        for source in ("moralchoice", "prompteval", "mtbench"):
            target = next(p for p in paths if p.parent.name == source)
            with self.subTest(source=source):
                target.unlink()
                with self.assertRaisesRegex(AssertionError, source):
                    core.require_inputs(self.analysis)
                target.write_bytes(b"restored")

    def test_every_expected_slot_is_individually_required(self):
        # Every fixed roster slot must independently reject all three bad states.
        # This exercises the real presence gate, not corpus contents.
        self.seed_files()
        for target in core.expected_input_files(self.analysis):
            for state in ("missing", "empty", "directory"):
                with self.subTest(path=target.name, state=state):
                    target.unlink()
                    if state == "empty":
                        target.write_bytes(b"")
                    elif state == "directory":
                        target.mkdir()
                    with self.assertRaises(AssertionError):
                        core.require_inputs(self.analysis)
                    if state == "directory":
                        target.rmdir()
                    elif state == "empty":
                        target.unlink()
                    target.write_bytes(b"synthetic presence-only fixture")
        core.require_inputs(self.analysis)

    def test_empty_or_directory_in_place_of_file_fails(self):
        self.seed_files()
        target = self.analysis / "mtbench" / "gpt4_pair.jsonl"
        target.write_bytes(b"")
        with self.assertRaisesRegex(AssertionError, "gpt4_pair"):
            core.require_inputs(self.analysis)
        target.unlink()
        target.mkdir()
        with self.assertRaisesRegex(AssertionError, "gpt4_pair"):
            core.require_inputs(self.analysis)


if __name__ == "__main__":
    unittest.main()
