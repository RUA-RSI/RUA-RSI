"""Feedback preparation and CLI forwarding without a model, simulator or station."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from rua_rsi.se3 import evolve_real


class TestSE3Feedback(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_curated_copy_hashes_and_excludes_private_material(self) -> None:
        source = self.root / "curated"
        source.mkdir()
        evidence = b"Observed rack displacement; insertion did not complete.\n"
        (source / "summary.md").write_bytes(evidence)
        (source / "tokens.md").write_text("excluded by filename")
        (source / "link.key").write_text("excluded by extension")
        (source / "diagnostic.json").write_text(json.dumps({"api_key": "example-private-value-123456"}))
        (source / "codex_home").mkdir()
        (source / "codex_home" / "notes.md").write_text("private cache")
        outside = self.root / "outside.md"
        outside.write_text("must not be followed")
        (source / "external.md").symlink_to(outside)
        (source / "external_dir").symlink_to(self.root, target_is_directory=True)
        ws = self.root / "workspace"
        result = evolve_real.copy_feedback(source, ws)
        self.assertEqual((ws / "feedback" / "summary.md").read_bytes(), evidence)
        self.assertEqual(result["files"], [{"path": "summary.md", "bytes": len(evidence), "sha256": hashlib.sha256(evidence).hexdigest()}])
        self.assertEqual(len(result["skipped"]), 6)
        self.assertEqual({p.name for p in (ws / "feedback").iterdir()}, {"summary.md", "manifest.json"})
        self.assertEqual(json.loads((ws / "feedback" / "manifest.json").read_text())["bundle_sha256"], result["bundle_sha256"])

    def test_raw_trial_and_overlapping_directories_rejected(self) -> None:
        trial = self.root / "trial"
        trial.mkdir()
        (trial / "trial.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "curated"):
            evolve_real.copy_feedback(trial, self.root / "ws")
        clean = self.root / "clean"
        clean.mkdir()
        with self.assertRaisesRegex(ValueError, "separate"):
            evolve_real.copy_feedback(clean, clean / "ws")

    def test_one_exposes_feedback_and_keeps_legacy_default(self) -> None:
        import rua_rsi.backends

        task = self.root / "task"
        (task / "frames").mkdir(parents=True)
        (task / "task.json").write_text(json.dumps({"task": "hang_mugs", "instruction": "hang both mugs", "max_steps": 7200}))
        source = self.root / "curated"
        source.mkdir()
        (source / "summary.md").write_text("The rack moved after contact.")
        seen = []

        class FakeBackend:
            model = "test-model"

            def build_env(self, **kwargs):
                return {}

            def run(self, text, ws, **kwargs):
                seen.append(text)
                return SimpleNamespace(to_json=lambda: {"ok": True})

        for feedback in (False, True):
            with self.subTest(feedback=feedback):
                out = self.root / ("with_feedback" if feedback else "legacy")
                args = ["one", "--task-dir", str(task), "--out", str(out), "--backend", "local", "--minutes", "1"]
                if feedback:
                    args += ["--feedback-dir", str(source)]
                with patch.object(rua_rsi.backends, "get_backend", return_value=FakeBackend()):
                    evolve_real.main(args)
                result = json.loads((out / "result.json").read_text())
                self.assertEqual(result["prompt"], "rsi_evolve_se3real_feedback.md" if feedback else evolve_real.PROMPT)
                self.assertIn('TASK: "hang both mugs"', seen[-1])
                self.assertNotIn("{max_steps}", seen[-1])
                self.assertEqual((out / "prompt.md").read_text(), seen[-1])
                if feedback:
                    self.assertEqual(result["feedback"]["files"][0]["path"], "summary.md")
                    self.assertTrue((out / "workspace" / "feedback" / "manifest.json").is_file())
                    self.assertIn("600 seconds", seen[-1])
                    self.assertIn("Bundle SHA-256:", seen[-1])
                else:
                    self.assertIsNone(result["feedback"])

    def test_batch_forwards_feedback_and_prompt(self) -> None:
        task = self.root / "task"
        task.mkdir()
        (task / "task.json").write_text(json.dumps({"task": "hanoi"}))
        source = self.root / "curated"
        source.mkdir()
        commands = []
        with patch.dict("sys.modules", {"rua_rsi.batch": SimpleNamespace(parse_gpus=lambda spec: spec.split(","))}), \
                patch.object(evolve_real.subprocess, "run", side_effect=lambda command, **kwargs: commands.append(command)):
            evolve_real.main(["batch", "--tasks", str(task), "--agents", "codex|bedrock|test-model|1",
                              "--gpus", "0", "--jobs", "1", "--gap", "0", "--out", str(self.root / "runs"),
                              "--feedback-dir", str(source), "--prompt", "rsi_evolve_se3real_feedback.md"])
        self.assertEqual(len(commands), 1)
        command = commands[0]
        self.assertEqual(command[command.index("--feedback-dir") + 1], str(source.resolve()))
        self.assertEqual(command[command.index("--prompt") + 1], "rsi_evolve_se3real_feedback.md")


if __name__ == "__main__":
    unittest.main()
