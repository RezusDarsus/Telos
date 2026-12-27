"""Native replay checks with tiny locally generated traces and no model downloads."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

try:
    import tkinter as tk
    from embodied.environment import NavigationEnv
    from embodied.studio import Viewer
except ModuleNotFoundError as exc:
    if exc.name not in ("tkinter", "_tkinter", "gymnasium", "numpy"):
        raise
    tk = None


@unittest.skipIf(tk is None, "Requires Tk and the continuous simulator dependencies")
class ReplayTests(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(str(exc))
        self.root.withdraw()
        self.addCleanup(self.root.destroy)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        env = NavigationEnv("warehouse")
        obs, _ = env.reset(seed=30170004)
        self.frames = [env.frame() | dict(action=None, skill=None, sensors=obs.tolist())]
        for _ in range(3):
            obs, *_ = env.step(1)
            self.frames.append(env.frame() | dict(action=1, skill=None, sensors=obs.tolist()))
        env.close()
        self.item = dict(checkpoint="warehouse return", family="warehouse",
                         scenario_seed=30170004, frames=self.frames)

    def saved(self):
        run = self.base / "lifelong_s20"
        run.mkdir()
        (run / "replays.json").write_text(json.dumps([self.item, self.item | {"checkpoint": "other"}]))
        return Viewer(self.root, self.base)

    def test_selection_seek_and_timer(self):
        view = self.saved()
        self.assertIn("lifelong_s20", view.identity.get())
        self.assertIn("30170004", view.identity.get())
        view.seek(-42)
        self.assertEqual(view.frame_id, 0)
        view.play_pause()
        self.assertIsNotNone(view.timer)
        view.episode.set("other")
        view.load_episode()
        self.assertIsNone(view.timer)
        self.assertEqual(view.frame_id, 0)
        view.seek(17)
        self.assertEqual(view.frame_id, 3)
        self.assertEqual(view.fields["Action"]["text"], "Forward")
        self.assertEqual(view.fields["Status"]["text"], "Ended")
        self.assertEqual(view.dist["text"], f'{self.frames[3]["goal_distance"]:.2f} m')
        view.shortcut(SimpleNamespace(widget=view.seed_box, keysym="Left"))
        self.assertEqual(view.frame_id, 3)
        view.shortcut(SimpleNamespace(widget=self.root, keysym="Left"))
        self.assertEqual(view.frame_id, 2)

    def test_missing_readings_and_floor_change(self):
        view = self.saved()
        view.seek(1)
        self.assertEqual(len(view.canvas.find_withtag("lidar")), 7)
        view.frames[2].update(sensors=[-1]*7, battery=None, floor=1)
        view.seek(2)
        self.assertFalse(view.canvas.find_withtag("lidar"))
        self.assertFalse(view.canvas.find_withtag("trail"))
        self.assertEqual(view.fields["Battery"]["text"], "—")
        self.assertEqual(view.fields["Floor"]["text"], 2)
        view.seek(3)
        self.assertFalse(view.canvas.find_withtag("trail"))
        view.rays.set(False)
        view.draw()
        self.assertFalse(view.canvas.find_withtag("lidar"))

    def test_invalid_seed_preserves_replay(self):
        view = self.saved()
        view.seek(1)
        before = view.frames
        for seed in ("abc", "-1", str(2**31)):
            view.seed.set(seed)
            view.explore()
            self.assertIs(view.frames, before)
            self.assertEqual(view.frame_id, 1)
            self.assertIn("integer seed", view.status.get())

    def test_legacy_mujoco_has_reactive_provenance(self):
        (self.base / "replay.json").write_text(json.dumps(self.frames))
        view = Viewer(self.root, self.base)
        self.assertIn("Reactive baseline", view.identity.get())
        self.assertIn("90100000", view.identity.get())
        self.assertEqual(view.engine["text"], "MuJoCo")

    def test_transfer_provenance(self):
        for policy in ("reactive", "lifelong_s20", "primitive_s20"):
            (self.base / f"{policy}-warehouse.json").write_text(json.dumps(
                self.item | dict(policy=policy, engine="mujoco")))
        view = Viewer(self.root, self.base)
        self.assertIn("lifelong_s20", view.identity.get())
        view.controller.set("reactive")
        view.load_physics()
        self.assertIn("Reactive baseline", view.identity.get())
        (self.base / "primitive_s20-warehouse.json").write_text(json.dumps(self.item))
        view.controller.set("primitive_s20")
        view.load_physics()
        self.assertFalse(view.frames)
        self.assertIn("controller", view.status.get())

    def test_missing_or_empty_replays(self):
        view = Viewer(self.root, self.base)
        self.assertFalse(view.frames)
        self.assertIn("No saved replays", view.status.get())
        run = self.base / "partial"
        run.mkdir()
        (run / "replays.json").write_text("[]")
        view.run_name.set(run.name)
        view.load_run()
        self.assertTrue(view.play.instate(["disabled"]))
        self.assertIn("No episodes", view.status.get())

    def test_chart_fits_compact_view_and_reflows(self):
        view = self.saved()
        self.root.tk.call("tk", "scaling", 120 / 72)
        self.root.geometry("720x610+4000+4000")
        self.root.deiconify()
        for width in (720, 960, 1280):
            self.root.geometry(f"{width}x610+4000+4000")
            self.root.update()
            self.assertEqual(view.narrow, width == 720)
            self.assertGreater(view.canvas.winfo_height(), 120)
            x, y, right, bottom = view.chart.bbox("all")
            self.assertGreaterEqual(min(x, y), 0)
            self.assertLessEqual(right, view.chart.winfo_width())
            self.assertLessEqual(bottom, view.chart.winfo_height())
            self.assertGreaterEqual(view.source.winfo_height(), view.source.winfo_reqheight())
