"""Inspect saved mobile robot episodes and run a frozen policy on a new map."""

from concurrent.futures import Future
import json
from math import ceil, cos, sin
from pathlib import Path
from threading import Thread
import tkinter as tk
from tkinter import ttk

from studio_theme import (ACCENT, BG, CANVAS, FONT, GOAL, GOLD, HAZARD, INK, LINE,
                          MONO, MUTED, PAPER, WALL, apply_theme)
from .environment import ACTION_NAMES, RAYS, ROBOT_RADIUS
from .worlds import CONTROL_INTERVAL, FAMILIES, HEIGHT, WIDTH, build_world


def simulate(directory, family, seed):
    """Load the final policy off the UI thread. No Tk calls are made here."""
    import torch
    from .learning import Learner
    torch.set_num_threads(1)
    model = Learner.load(directory / "final.pt")
    metadata = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    hint = metadata["hint_memory"].get(family, 0.75)
    return model.episode(family, seed, hint, capture=True)["frames"]


def label(parent, text="", *, size=14, color=INK, bold=False, mono=False, **kw):
    font = (MONO if mono else FONT, -size, "bold" if bold else "normal")
    return tk.Label(parent, text=text, fg=color, bg=parent["bg"], font=font,
                    padx=0, pady=0, anchor="w", **kw)


def reading(frame, key, spec="", suffix=""):
    value = frame.get(key)
    return "—" if value is None else format(value, spec) + suffix


class Viewer:
    def __init__(self, root, directory: Path):
        self.root, self.directory = root, directory
        root.title("ZER   /   Embodied Robot Lab")
        apply_theme(root)
        root.geometry(f"{min(1270, root.winfo_screenwidth()-44)}x{min(795, root.winfo_screenheight()-99)}+18+18")
        root.minsize(720, 610)
        self.runs = sorted(path for path in directory.glob("*/") if (path / "replays.json").is_file())
        self.transfers = {p.name.removesuffix("-warehouse.json"): p
                          for p in sorted(directory.glob("*-warehouse.json"))}
        self.physics = bool(self.transfers) or (directory / "replay.json").is_file()
        self.controller = tk.StringVar(root, next(iter(self.transfers), ""))
        self.frame_id, self.frames, self.timer = 0, [], None
        self.world = self.pending = self.poll_timer = self.narrow = None
        self.saved = {}
        self.run_name, self.episode, self.family = (tk.StringVar(root) for _ in range(3))
        self.family.set("warehouse")
        self.seed = tk.StringVar(root)
        self.step_no = tk.DoubleVar(root)
        self.rays = tk.BooleanVar(root, True)
        self.label = tk.StringVar(root, "Simulation replay")
        self.identity = tk.StringVar(root)
        self.status = tk.StringVar(root)
        self.layout()
        if self.physics:
            self.load_physics()
        elif self.runs:
            self.run_name.set(next((p.name for p in self.runs if p.name.startswith("lifelong")), self.runs[0].name))
            self.load_run()
        else:
            self.clear("No saved replays found. Open an experiment directory containing replays.json files.")
        for key in ("<Left>", "<Right>", "<space>"):
            root.bind(key, self.shortcut)
        root.bind("<Destroy>", self.cancel_callbacks, add="+")

    def cancel_callbacks(self, event):
        if event.widget == self.root:
            for timer in (self.timer, self.poll_timer):
                if timer is not None:
                    self.root.after_cancel(timer)
            self.timer = self.poll_timer = None

    def layout(self):
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(2, weight=1)
        bar = tk.Frame(self.root, bg=BG)
        bar.grid(row=0, column=0, sticky="ew", padx=18, pady=10)
        label(bar, "ZER", size=19, bold=True).pack(side="left")
        self.subtitle = label(bar, "Navigation research", color=MUTED, size=13)
        self.subtitle.pack(side="left", padx=(10, 20))
        self.title = label(bar, textvariable=self.label, size=21, bold=True)
        self.title.pack(side="left", padx=(8, 0))
        label(bar, textvariable=self.identity, mono=True, size=13).pack(side="right")
        self.toolbar = tk.Frame(self.root, bg=BG)
        self.toolbar.grid(row=1, column=0, sticky="ew", padx=18, pady=(0, 10))
        if not self.physics:
            self.selectors()
        else:
            if self.transfers:
                label(self.toolbar, "Controller", color=MUTED).pack(side="left")
                self.run_box = ttk.Combobox(self.toolbar, textvariable=self.controller, state="readonly",
                                            width=20, values=list(self.transfers))
                self.run_box.pack(side="left", padx=(6, 18))
                self.run_box.bind("<<ComboboxSelected>>", self.load_physics)
            label(self.toolbar, "MuJoCo   /   Recorded top-down replay", color=MUTED).pack(side="left")

        self.body = tk.Frame(self.root, bg=LINE, padx=1, pady=1)
        self.body.grid(row=2, column=0, sticky="nsew", padx=18)
        self.body.columnconfigure(0, weight=1)
        self.body.rowconfigure(0, weight=1)
        scene = tk.Frame(self.body, bg=PAPER)
        scene.grid(row=0, column=0, sticky="nsew")
        scene.columnconfigure(0, weight=1)
        scene.rowconfigure(1, weight=1)
        legend = tk.Frame(scene, bg=PAPER)
        legend.grid(row=0, column=0, sticky="ew", padx=14, pady=7)
        for mark, name, color in (("●", "Robot", ACCENT), ("◆", "Moving obstacle", HAZARD),
                                  ("◎", "Goal", GOAL), ("■", "Charger", "#906e14")):
            label(legend, mark, color=color, size=16).pack(side="left")
            label(legend, name, size=13).pack(side="left", padx=(4, 14))
        self.lidar = ttk.Checkbutton(legend, text="Lidar", variable=self.rays, command=self.draw)
        self.sensor_status = label(legend, color=MUTED, size=12)
        self.sensor_status.pack(side="right")
        self.canvas = tk.Canvas(scene, width=1, height=1, bg=CANVAS, highlightthickness=0)
        self.canvas.grid(row=1, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", lambda _: self.draw())
        controls = tk.Frame(scene, bg=PAPER)
        controls.grid(row=2, column=0, sticky="ew", padx=14, pady=10)
        self.play = ttk.Button(controls, text="Play", width=6, style="Accent.TButton", command=self.play_pause)
        self.play.pack(side="left")
        self.prev = ttk.Button(controls, text="Back", width=5, command=lambda: self.seek(self.frame_id-1))
        self.prev.pack(side="left", padx=6)
        self.next = ttk.Button(controls, text="Step", width=5, command=lambda: self.seek(self.frame_id+1))
        self.next.pack(side="left")
        self.count = label(controls, mono=True)
        self.count.pack(side="right")
        self.scale = ttk.Scale(controls, variable=self.step_no, from_=0, to=1,
                               command=lambda value: self.seek(round(float(value)), update=False))
        self.scale.pack(side="left", fill="x", expand=True, padx=14)
        self.inspector()
        self.body.bind("<Configure>", self.reflow)
        label(self.root, textvariable=self.status, size=13, color=MUTED).grid(
            row=3, column=0, sticky="ew", padx=18, pady=8)

    def selectors(self):
        self.saved_bar = tk.Frame(self.toolbar, bg=BG)
        self.saved_bar.pack(side="left")
        label(self.saved_bar, "Policy", color=MUTED).pack(side="left")
        self.run_box = ttk.Combobox(self.saved_bar, textvariable=self.run_name, state="readonly", width=17,
                                    values=[item.name for item in self.runs])
        self.run_box.pack(side="left", padx=(6, 12))
        self.run_box.bind("<<ComboboxSelected>>", self.load_run)
        label(self.saved_bar, "Replay", color=MUTED).pack(side="left")
        self.replays = ttk.Combobox(self.saved_bar, textvariable=self.episode, state="readonly", width=21)
        self.replays.pack(side="left", padx=6)
        self.replays.bind("<<ComboboxSelected>>", self.load_episode)
        self.new_bar = tk.Frame(self.toolbar, bg=BG)
        self.new_bar.pack(side="right")
        label(self.new_bar, "New world", color=MUTED).pack(side="left")
        self.family_box = ttk.Combobox(self.new_bar, textvariable=self.family, state="readonly",
                                       width=15, values=FAMILIES)
        self.family_box.pack(side="left", padx=(6, 12))
        label(self.new_bar, "Seed", color=MUTED).pack(side="left")
        self.seed_box = ttk.Entry(self.new_bar, textvariable=self.seed, width=11)
        self.seed_box.pack(side="left", padx=6)
        self.run_button = ttk.Button(self.new_bar, text="Run final policy", command=self.explore)
        self.run_button.pack(side="left")
        self.seed_box.bind("<Return>", lambda _: self.explore())

    def inspector(self):
        self.side = tk.Frame(self.body, bg=PAPER, padx=15, pady=10)
        self.state = tk.Frame(self.side, bg=PAPER)
        self.state.columnconfigure(1, weight=1)
        label(self.state, "Robot state", size=16, bold=True).grid(column=0, row=0, sticky="w", pady=(0, 5))
        self.fields, self.keys = {}, {}
        for i, key in enumerate(("Action", "Skill", "Speed", "Battery", "Floor", "Contacts", "Status"), 1):
            self.keys[key] = label(self.state, key, color=MUTED)
            self.keys[key].grid(row=i, column=0, sticky="w", pady=2)
            self.fields[key] = label(self.state, mono=True)
            self.fields[key].grid(row=i, column=1, sticky="e", padx=(12, 0))
        self.distance = tk.Frame(self.side, bg=PAPER)
        self.distance.columnconfigure(0, weight=1)
        label(self.distance, "Distance to goal", color=MUTED).grid(row=0, column=0, sticky="w")
        self.dist = label(self.distance, mono=True)
        self.dist.grid(row=0, column=1, sticky="e")
        self.chart = tk.Canvas(self.distance, width=1, height=75, bg=PAPER, highlightthickness=0)
        self.chart.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(4, 0))
        self.chart.bind("<Configure>", lambda _: self.plot())
        self.caption = label(self.distance, color=MUTED, size=12)
        self.caption.grid(row=2, column=0, columnspan=2, sticky="w")
        self.source = tk.Frame(self.side, bg=PAPER)
        self.engine = label(self.source, size=14, bold=True)
        self.engine.pack(anchor="w")
        self.description = label(self.source, size=13, color=MUTED, wraplength=245, justify="left")
        self.description.pack(anchor="w", pady=(3, 0))

    def reflow(self, event):
        narrow = event.width < 900
        if narrow != self.narrow:
            self.narrow = narrow
            self.side.grid_forget()
            self.state.grid_forget()
            self.distance.grid_forget()
            self.source.grid_forget()
            self.side.columnconfigure(0, weight=1, minsize=0 if narrow else 248)
            self.side.columnconfigure(1, weight=int(narrow))
            self.side.rowconfigure(1, weight=int(not narrow))
            self.state.columnconfigure(3, weight=int(narrow))
            for i, (key, field) in enumerate(self.fields.items()):
                column, row = divmod(i, 4 if narrow else 7)
                self.keys[key].grid_configure(row=row+1, column=column*2, padx=(14*column, 0))
                field.grid_configure(row=row+1, column=column*2+1, padx=(8, 0))
            if narrow:
                self.subtitle.pack_forget()
                self.side.grid(row=1, column=0, sticky="ew", pady=(1, 0))
                self.state.grid(row=0, column=0, sticky="new", padx=(0, 24))
                self.distance.grid(row=0, column=1, sticky="new")
                self.source.grid(row=1, column=0, columnspan=2, sticky="w", pady=(5, 0))
                self.engine.pack_configure(side="left", padx=(0, 10))
                self.description.pack_configure(side="left", pady=0)
                self.description.configure(wraplength=470)
            else:
                self.subtitle.pack(side="left", padx=(10, 12), before=self.title)
                self.engine.pack_configure(side="top", padx=0)
                self.description.pack_configure(side="top", pady=(3, 0))
                self.description.configure(wraplength=245)
                self.side.grid(row=0, column=1, sticky="ns", padx=(1, 0))
                self.state.grid(row=0, column=0, sticky="ew")
                self.distance.grid(row=1, column=0, sticky="ew", pady=8)
                self.source.grid(row=2, column=0, sticky="ew")
        if not self.physics:
            stacked = event.width < self.saved_bar.winfo_reqwidth() + self.new_bar.winfo_reqwidth() + 24
            if stacked != (self.new_bar.pack_info()["side"] == "top"):
                self.saved_bar.pack_forget()
                self.new_bar.pack_forget()
                self.saved_bar.pack(side="top" if stacked else "left", anchor="w")
                self.new_bar.pack(side="top" if stacked else "right", anchor="w", pady=(6, 0) if stacked else 0)

    def clear(self, message):
        self.stop()
        self.frames = []
        self.label.set("Simulation replay")
        self.identity.set("")
        self.status.set(message)
        self.canvas.delete("all")
        self.chart.delete("all")
        self.lidar.pack_forget()
        for w in [self.count, self.caption, self.description, self.sensor_status, self.dist, self.engine,
                  *self.fields.values()]:
            w.configure(text="")
        for w in (self.play, self.next, self.prev, self.scale):
            w.state(["disabled"])
        if not self.physics:
            self.run_button.state(["disabled"])

    def load_physics(self, event=None):
        try:
            path = self.transfers[self.controller.get()] if self.transfers else self.directory / "replay.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            if self.transfers and (not isinstance(data, dict) or data.get("engine") != "mujoco"
                                   or data.get("policy") != self.controller.get()):
                raise ValueError("Recording must identify its MuJoCo controller.")
            # Legacy physics.validate saves exactly one reactive warehouse rollout.
            if isinstance(data, list):
                data = dict(policy="reactive", scenario_seed=90_100_000, family="warehouse", frames=data)
            policy = data["policy"]
            self.run_name.set("Reactive baseline" if policy == "reactive" else policy)
            self.use_frames(data["family"].replace("_", " ").capitalize(), data["frames"],
                            build_world(data["family"], data["scenario_seed"]))
        except (OSError, ValueError, TypeError, KeyError) as exc:
            self.clear(f"Cannot read MuJoCo recording. {exc}")

    def load_run(self, event=None):
        self.saved = {}
        try:
            path = self.directory / self.run_name.get() / "replays.json"
            self.saved = {item["checkpoint"]: item for item in json.loads(path.read_text(encoding="utf-8"))}
            if not self.saved:
                raise ValueError("No episodes recorded.")
        except (OSError, ValueError, TypeError, KeyError) as exc:
            self.replays["values"] = []
            self.episode.set("")
            self.clear(f"Cannot load saved run. {exc}")
            return
        self.replays["values"] = list(self.saved)
        self.episode.set("warehouse return" if "warehouse return" in self.saved else next(iter(self.saved)))
        self.load_episode()

    def load_episode(self, event=None):
        try:
            item = self.saved[self.episode.get()]
            self.use_frames(item["checkpoint"].capitalize(), item["frames"],
                            build_world(item["family"], item["scenario_seed"]))
        except (ValueError, KeyError, TypeError) as exc:
            self.clear(f"Cannot load saved replay. {exc}")
            return
        self.family.set(item["family"])
        self.seed.set(str(item["scenario_seed"]))

    def explore(self):
        if not self.run_name.get() or self.pending is not None or self.run_button.instate(["disabled"]):
            return
        try:
            seed = int(self.seed.get())
            if not 0 <= seed < 2**31:
                raise ValueError
        except ValueError:
            self.status.set("Enter an integer seed between 0 and 2,147,483,647.")
            self.seed_box.focus_set()
            return
        self.stop()
        family = self.family.get()
        directory = self.directory / self.run_name.get()
        self.status.set(f"Running {directory.name} final policy on {family}, seed {seed}…")
        widgets = (self.run_box, self.replays, self.family_box, self.seed_box, self.run_button)
        for widget in widgets:
            widget.state(["disabled"])
        job = self.pending = Future()

        def run():
            try:
                job.set_result(simulate(directory, family, seed))
            except Exception as exc:
                job.set_exception(exc)

        def finish():
            if not job.done():
                self.poll_timer = self.root.after(60, finish)
                return
            self.pending = self.poll_timer = None
            for widget in widgets:
                widget.state(["!disabled"])
            try:
                self.use_frames(family.replace("_", " ").capitalize(), job.result(),
                                build_world(family, seed), generated=True)
            except Exception as exc:
                self.status.set(f"Could not run the final policy. {exc}")
                return
            self.episode.set("")
            self.run_button.focus_set()

        Thread(target=run, daemon=True).start()
        self.poll_timer = self.root.after(60, finish)

    def use_frames(self, name, frames, world, *, generated=False):
        if not frames or not all(isinstance(f, dict) and {"x", "y", "yaw", "floor", "goal",
                                                         "walls", "actors"} <= f.keys() for f in frames):
            raise ValueError("Missing or incomplete frame data.")
        for frame in frames:
            action = frame.get("action")
            if action is not None and (not isinstance(action, int) or not 0 <= action < len(ACTION_NAMES)):
                raise ValueError("Unknown primitive action.")
        self.stop()
        self.frames, self.world = frames, world
        self.label.set(name)
        self.identity.set(f"{self.run_name.get()}   /   seed {world.seed}")
        self.scale.configure(to=max(1, len(frames)-1))
        for widget in (self.play, self.scale):
            widget.state(["!disabled"])
        if not self.physics:
            self.run_button.state(["!disabled"])
        last = frames[-1]
        outcome = {True: "Goal reached", False: "Goal missed", None: "Outcome unavailable"}[last.get("success")]
        self.status.set(f"Full episode    /    {outcome}    ·    {reading(last, 'contacts')} contacts    ·    "
                        f"{reading(last, 'energy', '.3f')} normalized battery used    ·    "
                        f"{reading(last, 'charge', '.3f')} recharged")
        self.engine.configure(text="MuJoCo" if self.physics else "Continuous simulator")
        if self.physics:
            desc = "Recorded top-down view of wheel and contact dynamics."
        elif generated:
            desc = "New simulation using the frozen final policy. No learning during playback."
        else:
            desc = "Selected evaluation replay. Successful runs were preferred when available."
        self.description.configure(text=desc)
        self.caption.configure(text="Full episode · includes 3 m floor penalty" if world.elevator
                               else "Full episode · marker at current step")
        self.lidar.pack_forget()
        if any(f.get("sensors") for f in frames):
            self.lidar.pack(side="right", padx=(8, 0))
        self.seek(0)

    def shortcut(self, event):
        if isinstance(event.widget, (ttk.Combobox, ttk.Entry, ttk.Scale)):
            return
        if event.keysym == "space":
            if isinstance(event.widget, (ttk.Button, ttk.Checkbutton)):
                return
            self.play_pause()
        else:
            self.seek(self.frame_id + (1 if event.keysym == "Right" else -1))
        return "break"

    def stop(self):
        if self.timer is not None:
            self.root.after_cancel(self.timer)
        self.timer = None
        self.play.configure(text="Play")
        self.fields["Status"].configure(text="Paused")

    def seek(self, value, update=True, *, playing=False):
        if not self.frames:
            return
        if not playing:
            self.stop()
        end = len(self.frames)-1
        i = self.frame_id = int(max(0, min(value, end)))
        if update:
            self.step_no.set(i)
        self.count.configure(text=f"{i} / {end}")
        self.prev.state(["disabled" if i == 0 else "!disabled"])
        self.next.state(["disabled" if i == end else "!disabled"])
        f = self.frames[i]
        action, skill = f.get("action"), f.get("skill")
        values = {
            "Action": "Ready" if action is None else ACTION_NAMES[action].capitalize(),
            "Skill": "None" if skill is None else f"Option {skill+1}",
            "Speed": reading(f, "speed", ".2f", " m/s"),
            "Battery": reading(f, "battery", ".0%"),
            "Floor": f["floor"]+1,
            "Contacts": reading(f, "contacts"),
            "Status": "Ended" if i == end else "Playing" if playing else "Paused",
        }
        for key, value in values.items():
            self.fields[key].configure(text=value)
        self.dist.configure(text=reading(f, "goal_distance", ".2f", " m"))
        self.draw()
        self.plot()

    def play_pause(self):
        if self.timer is not None:
            self.stop()
        elif self.frames:
            self.play.configure(text="Pause")
            if self.frame_id == len(self.frames)-1:
                self.seek(0, playing=True)
            self.advance()

    def advance(self):
        self.timer = None
        if self.frame_id < len(self.frames)-1:
            self.seek(self.frame_id+1, playing=True)
        if self.frame_id >= len(self.frames)-1:
            self.play.configure(text="Play")
        else:
            self.timer = self.root.after(round(CONTROL_INTERVAL*1000), self.advance)

    def plot(self):
        chart = self.chart
        chart.delete("all")
        if not self.frames or chart.winfo_width() < 60:
            return
        distances = [f.get("goal_distance") for f in self.frames]
        ceiling = max(1, ceil(max((d for d in distances if d is not None), default=0)))
        right = chart.winfo_width()-14
        for y, value in ((9, ceiling), (54, 0)):
            chart.create_text(2, y, anchor="w", text=value, fill=MUTED, font=(MONO, -11))
            chart.create_line(22, y, right, y, fill=LINE)
        for x, i in ((22, 0), (right, len(distances)-1)):
            chart.create_text(x, 66, text=i, fill=MUTED, font=(MONO, -11))
        prev = None
        for i, d in enumerate(distances):
            x = 22 + (right-22)*i/max(1, len(distances)-1)
            if i == self.frame_id:
                chart.create_line(x, 5, x, 55, fill=MUTED, dash=(3, 3))
            if d is None:
                prev = None
                continue
            y = 54 - 45*d/ceiling
            if prev:
                chart.create_line(*prev, x, y, fill=ACCENT, width=2)
            if i == self.frame_id:
                chart.create_oval(x-4, y-4, x+4, y+4, fill=ACCENT, outline="")
            prev = x, y

    def draw(self):
        c = self.canvas
        c.delete("all")
        if not self.frames:
            return
        f = self.frames[self.frame_id]
        w, h = c.winfo_width(), c.winfo_height()
        scale = max(1, min((w-28)/WIDTH, (h-28)/HEIGHT))
        left, bottom = (w-WIDTH*scale)/2, (h+HEIGHT*scale)/2

        def xy(x, y):
            return left+x*scale, bottom-y*scale

        def rectangle(box, fill, outline=""):
            c.create_rectangle(*xy(*box[:2]), *xy(*box[2:]), fill=fill, outline=outline)

        def circle(x, y, r, fill, outline=""):
            c.create_oval(*xy(x-r, y-r), *xy(x+r, y+r), fill=fill, outline=outline, width=1.5)

        rectangle((0, 0, WIDTH, HEIGHT), PAPER, "#9ba49d")
        for x in range(1, int(WIDTH)):
            c.create_line(*xy(x, 0), *xy(x, HEIGHT), fill="#e1e5df")
        for y in range(1, int(HEIGHT)):
            c.create_line(*xy(0, y), *xy(WIDTH, y), fill="#e1e5df")
        for surface in self.world.surfaces:
            if surface.activation <= self.frame_id * CONTROL_INTERVAL:
                rectangle(surface.box, "#dce9ef")
        for box in f["walls"]:
            rectangle(box, WALL)
        for x, y, r, _ in f["actors"]:
            circle(x, y, r, "#f6dfce", HAZARD)
            s = r*.45
            c.create_polygon(*xy(x-s,y), *xy(x,y+s), *xy(x+s,y), *xy(x,y-s), fill=HAZARD)
        if f["floor"] == 0 and f.get("charger"):
            x, y = f["charger"]
            circle(x, y, .63, "#f8eabb", "#906e14")
            c.create_polygon(*xy(x+.08,y+.34), *xy(x-.2,y-.06), *xy(x,y-.06),
                             *xy(x-.08,y-.34), *xy(x+.2,y+.08), *xy(x,y+.08), fill="#81600b")
        if f.get("elevator") and f["floor"] == 0:
            circle(*f["elevator"], .58, GOLD, WALL)
            c.create_text(*xy(*f["elevator"]), text="Lift", font=(FONT,-12), fill=INK)
        same = f["floor"] == f.get("floor_goal", 0)
        circle(*f["goal"], .66, "#d6eae0" if same else CANVAS, GOAL if same else MUTED)
        if same:
            circle(*f["goal"], .30, "", GOAL)
            circle(*f["goal"], .08, GOAL)
        else:
            c.create_text(*xy(*f["goal"]), text=f'F{f["floor_goal"]+1}', font=(FONT,-12), fill=MUTED)
        trail = []
        for step in self.frames[:self.frame_id+1]:
            if step["floor"] == f["floor"]:
                trail.extend(xy(step["x"], step["y"]))
            else:
                trail.clear()
        if len(trail) >= 4:
            c.create_line(*trail, fill=ACCENT, width=3, joinstyle="round", tags="trail")
        x, y, yaw = f["x"], f["y"], f["yaw"]
        sensors = (f.get("sensors") or [])[-len(RAYS):]
        self.sensor_status.configure(text="" if any(s is not None and s >= 0 for s in sensors)
                                     else "Lidar unavailable")
        if self.rays.get():
            for angle, value in zip(RAYS, sensors):
                if value is not None and value >= 0:
                    length = value * self.world.sensor_range
                    c.create_line(*xy(x, y), *xy(x+length*cos(yaw+angle), y+length*sin(yaw+angle)),
                                  fill="#377e78", dash=(4, 4), tags="lidar")
        circle(x, y, ROBOT_RADIUS, ACCENT, PAPER)
        def local(dx, dy):
            return xy(x+dx*cos(yaw)-dy*sin(yaw), y+dx*sin(yaw)+dy*cos(yaw))
        c.create_polygon(*local(-.11,.14), *local(.18,0), *local(-.11,-.14), *local(-.04,0), fill="white")


def open_studio(directory):
    window = tk.Tk()
    Viewer(window, directory)
    window.mainloop()
