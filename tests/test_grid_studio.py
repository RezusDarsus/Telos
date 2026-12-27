"""Exercise native Tk controls with a small, generated benchmark fixture."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from robotics.experiment import run

try:
    import tkinter as tk
    from robotics.studio import SHOWCASE, Studio
except ImportError:
    tk = None


@unittest.skipIf(tk is None, "Tk is unavailable")
class GridStudioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scratch = TemporaryDirectory()
        cls.addClassCleanup(cls.scratch.cleanup)
        cls.directory = Path(cls.scratch.name)
        cls.path = cls.directory / "matrix" / "runs" / "Library-static-fixed_p50_s000"
        run(0, "Library-static-fixed", "50", 24, 5, cls.path)
        (cls.directory / "matrix" / "manifest.json").write_text(json.dumps({
            "configuration": {"budget": 24},
            "status": "complete",
            "planned_runs": ["runs/" + cls.path.name],
        }), encoding="utf-8")

    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError as error:
            self.skipTest(str(error))
        self.root.withdraw()
        self.addCleanup(self.root.destroy)

    def test_replay_controls_and_withheld_evidence(self):
        view = Studio(self.root, self.directory)
        self.assertEqual(view.episode_name.get(), SHOWCASE)
        self.assertIn("world ", view.source.get())
        self.assertIn("24 withheld", view.probe_summary.get())
        view.seek(-1)
        self.assertEqual(view.index, 0)
        view.toggle()
        self.assertIsNotNone(view.pending)
        view.change_campaign(keep_selection=True)
        self.assertTrue(view.playing)
        view.episode_name.set(next(label for label in view.events if "miss" in label))
        view.change_episode()
        self.assertIsNone(view.pending)
        self.assertFalse(view.playing)
        view.seek(10_000)
        self.assertEqual(view.index, len(view.frames) - 1)
        self.assertEqual(view.details["Outcome"].get(), "Goal missed")
        self.assertIn("units", view.details["Battery"].get())
        view.scrub("1")
        self.assertEqual(view.index, 1)

    def test_mismatch_clears_old_frames(self):
        view = Studio(self.root, self.directory)
        self.assertTrue(view.frames)
        view.saved_trace = []
        view.change_episode()
        self.assertIn("diverged", view.status.get())
        self.assertFalse(view.frames)
        self.assertTrue(view.play_button.instate(["disabled"]))

    def test_empty_campaign_and_incomplete_run(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            view = Studio(self.root, directory)
            self.assertIn("No benchmark", view.board_meta.get())
            path = directory / "partial"
            path.mkdir()
            (path / "manifest.json").write_text('{"planned_runs":["one"]}', encoding="utf-8")
            view.refresh_campaigns()
            self.assertEqual(view.campaign.get(), "partial")
            run_path = path / "runs" / "one"
            run_path.mkdir(parents=True)
            for file in ("episodes.jsonl", "policy.json"):
                (run_path / file).touch()
            view.refresh_campaigns()
            self.assertFalse(view.runs)
            self.assertIsNone(view.world)
            self.assertTrue(view.probe_button.instate(["disabled"]))
