"""Desktop viewer for benchmark campaigns and replayable navigation policies."""

import json
from pathlib import Path
from random import Random
import tkinter as tk
from tkinter import ttk

from .experiment import GENERATIONS, cached_world, run_episode
from .knowledge import Memory
from .learning import Agent
from .twin import DIRECTIONS, TERRAIN_ENERGY, Navigation, Scenario

from studio_theme import (
    ACCENT, BG, CANVAS, FONT, GOAL, HAZARD, INK, LINE, MONO, MUTED, PAPER, WALL, apply_theme,
)

TERRAINS = ("#dcebe1", "#f2e7d7")
SHOWCASE = "Selected showcase · highest unseen utility"
RUN_FILES = ("summary.json", "episodes.jsonl", "memory.json", "policy.json", "demo.json")

ARM_LABELS = {
    "A": "A · Standard RL",
    "B": "B · RL with prior knowledge",
    "C": "C · Evolutionary RL",
    "D-local": "D-local · Fixed skill library",
    "D": "D · Gemini skill library",
    "E": "E · Full local agent",
    "E-live": "E-live · Full agent with Gemini",
    "E-fixed": "E-fixed · Fixed beliefs",
    "E-random": "E-random · Random probe order",
    "E-static": "E-static · Static objectives",
    "E-reset": "E-reset · Reset at layout shift",
    "E-single": "E-single · Single-phase skills",
    "E-no-evolution": "E-no-evolution · Fixed library",
    "Library-static-fixed": "Library · Static weights and fixed beliefs",
    "Library-static-updated": "Library · Static weights and updated beliefs",
    "Library-adaptive-fixed": "Library · Adaptive weights and fixed beliefs",
    "Library-adaptive-updated": "Library · Adaptive weights and updated beliefs",
}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def list_runs(campaign: Path) -> list[Path]:
    runs = campaign / "runs"
    if not runs.is_dir():
        return []
    return sorted(path for path in runs.iterdir() if all((path / name).is_file() for name in RUN_FILES))


def episode_choices(run: Path) -> dict:
    episodes = {SHOWCASE: read_json(run / "demo.json")["scenario"]}
    with (run / "episodes.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            if item["generation"] != GENERATIONS or item["split"] not in ("retention", "shift", "unseen"):
                continue
            scenario = item["scenario"]
            context = scenario["context"].replace("_", " ")
            outcome = "goal" if item["success"] else "miss"
            label = f'{item["split"].title()} · {context} · {outcome} · {scenario["seed"]}'
            episodes[label] = scenario
    return episodes


def timeline(agent: Agent, scenario: Scenario):
    result = run_episode(agent, scenario)
    env = Navigation(cached_world(scenario))
    frames = [(env.point, env.heading, env.tick, env.battery, "Ready", "—")]
    for x, y, action, skill in result["trace"]:
        env.step(action)
        if env.point != (x, y):
            raise ValueError("The policy trace diverged from the simulator.")
        option = "primitive" if action == skill else skill
        frames.append((env.point, env.heading, env.tick, env.battery, action, option))
    return env.world, result, frames


class Studio:
    def __init__(self, root: tk.Tk, directory: Path, campaign: str = ""):
        self.root = root
        self.directory = directory
        self.root.title("ZER · Grid navigation")
        width = min(1250, max(720, self.root.winfo_screenwidth() - 48))
        height = min(810, max(575, self.root.winfo_screenheight() - 118))
        self.root.geometry(f"{width}x{height}+20+20")
        self.root.minsize(min(950, width), min(610, height))
        self.style = apply_theme(root)
        self.campaign = tk.StringVar(value=campaign)
        self.run_name = tk.StringVar()
        self.episode_name = tk.StringVar()
        self.speed = tk.StringVar(value="1×")
        self.progress_text = tk.StringVar(value="Reading campaign results…")
        self.status = tk.StringVar()
        self.board_meta = tk.StringVar(value="Choose a saved run")
        self.position = tk.DoubleVar()
        self.events = {}
        self.world = self.result = None
        self.frames = []
        self.summary = {}
        self.agent = None
        self.index = 0
        self.playing = False
        self.pending = None
        self.runs = []
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(2, weight=1)
        self.source = tk.StringVar()
        self.probe_summary = tk.StringVar()
        self.wide = None
        self.poll_id = None
        self.loaded_campaign = None
        self.layout()
        self.refresh_campaigns()
        self.poll_id = self.root.after(4000, self.poll)
        self.root.bind("<Destroy>", self.on_destroy, add="+")
        self.root.bind("<Configure>", self.reflow, add="+")
        for key in ("Left", "Right", "space"):
            self.root.bind(f"<{key}>", self.key)

    def on_destroy(self, event):
        if event.widget == self.root and self.poll_id is not None:
            self.root.after_cancel(self.poll_id)
            self.poll_id = None
            if self.pending is not None:
                self.root.after_cancel(self.pending)
                self.pending = None

    def key(self, event):
        if isinstance(event.widget, (ttk.Combobox, ttk.Scale, ttk.Entry, ttk.Button)):
            return
        if event.keysym == "space":
            self.toggle()
        else:
            self.step(-1 if event.keysym == "Left" else 1)
        return "break"

    def label(self, parent, text="", *, variable=None, font=(FONT, -14), color=INK, bg=PAPER, wrap=0):
        return tk.Label(parent, text=text, textvariable=variable, font=font, fg=color, bg=bg,
                        anchor="w", justify="left", wraplength=wrap, padx=0, pady=0)

    def layout(self):
        self.style.configure("Horizontal.TProgressbar", troughcolor=LINE, background=ACCENT,
                             bordercolor=LINE, lightcolor=ACCENT, darkcolor=ACCENT)
        header = tk.Frame(self.root, bg=BG, padx=18, pady=10)
        header.grid(row=0, column=0, columnspan=3, sticky="ew")
        self.label(header, "ZER", font=(FONT, -19, "bold"), bg=BG).pack(side="left")
        self.label(header, "Navigation research", font=(FONT, -13), color=MUTED, bg=BG).pack(
            side="left", padx=(12, 24))
        self.label(header, "Grid navigation", font=(FONT, -21, "bold"), bg=BG).pack(side="left")
        self.label(header, variable=self.source, font=(MONO, -13), bg=BG).pack(side="right")

        self.filters = tk.Frame(self.root, bg=PAPER, padx=14, pady=10)
        self.fields = []
        for label, variable, handler in (
            ("Campaign", self.campaign, self.change_campaign),
            ("Saved run", self.run_name, self.change_run),
            ("Evaluation episode", self.episode_name, self.change_episode),
        ):
            field = tk.Frame(self.filters, bg=PAPER)
            self.label(field, label, color=MUTED, font=(FONT, -13)).pack(anchor="w", pady=(0, 4))
            combo = ttk.Combobox(field, textvariable=variable, state="readonly", width=1,
                                 font=(FONT, -13))
            combo.pack(fill="x")
            combo.bind("<<ComboboxSelected>>", handler)
            self.fields.append((field, combo))
        self.campaign_combo, self.run_combo, self.episode_combo = (item[1] for item in self.fields)
        self.refresh_button = ttk.Button(self.filters, text="Refresh", width=7, command=self.refresh_campaigns)
        self.guide = tk.Frame(self.filters, bg=PAPER)
        tk.Frame(self.guide, bg=LINE, height=1).pack(fill="x", pady=(12, 16))
        self.label(self.guide, "Reading the map", font=(FONT, -16, "bold")).pack(anchor="w")
        for text, fill in (("Lower energy cost", TERRAINS[0]), ("Nominal cost", PAPER),
                           ("Higher energy cost", TERRAINS[1]), ("Wall", WALL)):
            row = tk.Frame(self.guide, bg=PAPER)
            row.pack(fill="x", pady=(9, 0))
            tk.Frame(row, width=14, height=14, bg=fill, highlightthickness=1,
                     highlightbackground=LINE).pack(side="left", padx=(0, 9))
            self.label(row, text, color=MUTED, font=(FONT, -13)).pack(side="left")
        self.label(self.guide, "Space to play or pause\nArrow keys to step", color=MUTED,
                   font=(FONT, -13)).pack(anchor="w", pady=(16, 0))

        viewer = tk.Frame(self.root, bg=PAPER)
        viewer.grid(row=2, column=1, sticky="nsew")
        viewer.columnconfigure(0, weight=1)
        viewer.rowconfigure(1, weight=1)
        self.label(viewer, variable=self.board_meta, font=(FONT, -15, "bold")).grid(
            row=0, column=0, sticky="ew", padx=14, pady=9)
        self.board = tk.Canvas(viewer, bg=CANVAS, width=1, height=1, highlightthickness=0)
        self.board.grid(row=1, column=0, sticky="nsew")
        self.board.bind("<Configure>", lambda event: self.draw())
        controls = tk.Frame(viewer, bg=PAPER, padx=12, pady=10)
        controls.grid(row=2, column=0, sticky="ew")
        self.play_button = ttk.Button(controls, text="Play", width=6, style="Accent.TButton", command=self.toggle)
        self.play_button.pack(side="left")
        self.back = ttk.Button(controls, text="Back", width=5, command=lambda: self.step(-1))
        self.forward = ttk.Button(controls, text="Step", width=5, command=lambda: self.step(1))
        self.back.pack(side="left", padx=(7, 0))
        self.forward.pack(side="left", padx=7)
        self.slider = ttk.Scale(controls, from_=0, to=1, variable=self.position, command=self.scrub)
        self.slider.pack(side="left", fill="x", expand=True, padx=4)
        ttk.Combobox(controls, state="readonly", textvariable=self.speed,
                     values=("0.5×", "1×", "2×", "4×"), width=4).pack(side="right", padx=(6, 0))

        sidebar = tk.Frame(self.root, bg=PAPER, padx=16, pady=10)
        sidebar.grid(row=2, column=2, sticky="nsew", padx=(1, 18))
        self.label(sidebar, "Robot state", font=(FONT, -16, "bold")).pack(anchor="w")
        self.details = {}
        for key in ("Step", "Action", "Skill", "Battery", "Outcome"):
            row = tk.Frame(sidebar, bg=PAPER)
            row.pack(fill="x", pady=(3, 0))
            self.label(row, key, color=MUTED).pack(side="left")
            variable = self.details[key] = tk.StringVar(value="—")
            self.label(row, variable=variable, font=(MONO, -14)).pack(side="right")
        tk.Frame(sidebar, bg=LINE, height=1).pack(fill="x", pady=8)
        self.label(sidebar, "Terrain belief accuracy", font=(FONT, -16, "bold")).pack(anchor="w")
        self.history = tk.Canvas(sidebar, width=254, height=99, bg=PAPER, highlightthickness=0)
        self.history.pack(fill="x", pady=(4, 3))
        self.training = tk.StringVar()
        self.label(sidebar, variable=self.training, color=MUTED, font=(FONT, -13)).pack(fill="x")
        tk.Frame(sidebar, bg=LINE, height=1).pack(fill="x", pady=8)
        self.probe_button = ttk.Button(sidebar, text="Probes", width=7, command=self.show_probes)
        self.probe_button.pack(side="left", anchor="n")
        self.label(sidebar, variable=self.probe_summary, color=MUTED, font=(FONT, -13)).pack(
            side="left", anchor="n", padx=(12, 0))

        footer = tk.Frame(self.root, bg=BG)
        footer.grid(row=3, column=0, columnspan=3, sticky="ew", padx=18, pady=8)
        footer.columnconfigure(1, weight=1)
        self.progress = ttk.Progressbar(footer, length=130, mode="determinate")
        self.progress.grid(row=1, column=0, padx=(0, 10))
        self.label(footer, variable=self.progress_text, color=MUTED, bg=BG, font=(FONT, -13)).grid(
            row=1, column=1, sticky="w")
        self.label(footer, variable=self.status, bg=BG, font=(FONT, -13)).grid(
            row=0, column=0, columnspan=2, sticky="ew", pady=(0, 4))
        self.reflow()

    def reflow(self, event=None):
        if event is not None and event.widget != self.root:
            return
        wide = (event.width if event else self.root.winfo_width()) >= 1170
        if wide == self.wide:
            return
        self.wide = wide
        self.filters.grid(row=2 if wide else 1, column=0, columnspan=1 if wide else 3,
                          sticky="nsew", padx=(18, 1 if wide else 18), pady=(0, 0 if wide else 1))
        self.board.master.grid_configure(padx=(0 if wide else 18, 0))
        for i, (field, _) in enumerate(self.fields):
            self.filters.columnconfigure(i, weight=0 if wide else (2, 4, 4)[i],
                                         minsize=276 if wide and not i else 0)
            field.grid(row=i if wide else 0, column=0 if wide else i, sticky="ew",
                       padx=(0, 0 if wide else 12), pady=(0, 12 if wide else 0))
        self.refresh_button.grid(row=3 if wide else 0, column=0 if wide else 3, sticky="sw")
        if wide:
            self.guide.grid(row=4, column=0, sticky="ew")
        else:
            self.guide.grid_remove()

    def refresh_campaigns(self):
        campaigns = []
        for path in self.directory.glob("*/manifest.json"):
            try:
                if "planned_runs" in read_json(path):
                    campaigns.append(path.parent.name)
            except (OSError, ValueError):
                # A running campaign can be between manifest writes.
                if (path.parent / "runs").is_dir():
                    campaigns.append(path.parent.name)
        campaigns.sort()
        self.campaign_combo["values"] = campaigns
        selected = self.campaign.get()
        if not campaigns:
            self.campaign.set("")
        elif selected not in campaigns:
            self.campaign.set("benchmark" if "benchmark" in campaigns else campaigns[0])
        self.change_campaign(keep_selection=True)

    def poll(self):
        if self.campaign.get():
            self.change_campaign(keep_selection=True)
        else:
            self.refresh_campaigns()
        self.poll_id = self.root.after(4000, self.poll)

    def change_campaign(self, event=None, *, keep_selection=False):
        name = self.campaign.get()
        if not name:
            self.clear_run("No benchmark campaigns found")
            self.run_name.set("")
            self.run_combo["values"] = ()
            self.progress["value"] = 0
            self.progress_text.set("Run a grid benchmark, then select Refresh.")
            return
        self.root.title(f"ZER · Grid navigation · {name}")
        directory = self.directory / name
        self.runs = list_runs(directory)
        self.run_combo["values"] = [run.name for run in self.runs]
        try:
            manifest = read_json(directory / "manifest.json")
            total = len(manifest["planned_runs"])
            budget = manifest["configuration"]["budget"] * GENERATIONS
            done = len(self.runs)
            self.progress["value"] = 100 * done / max(1, total)
            self.progress_text.set(f'{manifest["status"].capitalize()} · {done:,}/{total:,} runs available · '
                                   f'{done * budget:,}/{total * budget:,} training episodes in saved runs')
        except (OSError, ValueError, KeyError, TypeError):
            self.progress["value"] = 0
            self.progress_text.set("Campaign progress is updating.")
        current = self.run_name.get()
        choices = list(self.run_combo["values"])
        if keep_selection and current in choices and self.world is not None and self.loaded_campaign == name:
            return
        if choices:
            self.run_name.set(next((name for name in choices if name.startswith("E_p50_")), choices[0]))
            self.change_run()
        else:
            self.run_name.set("")
            self.clear_run("Waiting for a complete saved run")

    def clear_run(self, message):
        self.stop()
        self.episode_name.set("")
        self.episode_combo["values"] = ()
        self.world = self.agent = self.result = None
        self.frames = []
        self.events = {}
        self.summary = {}
        self.index = 0
        self.position.set(0)
        self.history.delete("all")
        for variable in (self.source, self.status, self.training, self.probe_summary):
            variable.set("")
        for variable in self.details.values():
            variable.set("—")
        for control in (self.play_button, self.forward, self.back, self.slider, self.probe_button):
            control.state(["disabled"])
        self.board_meta.set(message)
        self.draw()

    def change_run(self, event=None):
        self.clear_run("Loading saved run")
        path = self.directory / self.campaign.get() / "runs" / self.run_name.get()
        try:
            self.summary = read_json(path / "summary.json")
            memory = Memory.load(path / "memory.json")
            self.agent = Agent.load(path / "policy.json", memory, Random(0))
            self.events = episode_choices(path)
            self.saved_trace = read_json(path / "demo.json")["trace"]
            self.draw_history()
        except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
            self.clear_run("Run unavailable")
            self.status.set(f"Run could not be loaded. {error}")
            return
        self.loaded_campaign = self.campaign.get()
        self.episode_combo["values"] = list(self.events)
        self.episode_name.set(SHOWCASE)
        self.change_episode()

    def change_episode(self, event=None):
        self.stop()
        scenario = self.events.get(self.episode_name.get())
        if scenario is None:
            return
        try:
            world, result, frames = timeline(self.agent, Scenario(**scenario))
            if self.episode_name.get() == SHOWCASE and [list(row) for row in result["trace"]] != self.saved_trace:
                raise ValueError("Replay diverged from the saved trajectory.")
            arm = ARM_LABELS.get(self.summary["arm"], self.summary["arm"])
        except (ValueError, KeyError, TypeError, IndexError) as error:
            self.clear_run("Replay unavailable")
            self.status.set(f"Episode could not be replayed. {error}")
            return
        self.world, self.result, self.frames = world, result, frames
        for control in (self.play_button, self.slider, self.probe_button):
            control.state(["!disabled"])
        self.slider.configure(to=max(1, len(self.frames) - 1))
        self.source.set(f'{self.run_name.get()}   /   world {scenario["seed"]}')
        self.board_meta.set(f'{scenario["layout"].title()}  /  {scenario["context"].replace("_", " ").title()}')
        outcome = "Goal reached" if result["success"] else "Goal missed"
        self.status.set(f'{arm}    /    Final result · {outcome}    /    {result["energy"]:.2f} energy units    /    '
                        f'{result["collisions"]} collisions    /    {result["shield"]} shield interventions')
        self.seek(0)

    def show_probes(self):
        if self.agent is None or self.world is None:
            return
        window = tk.Toplevel(self.root)
        window.title("Terrain probe evidence")
        window.configure(bg=PAPER, padx=14, pady=12)
        window.resizable(True, True)
        self.label(window, self.run_name.get(), font=(FONT, -17, "bold")).pack(anchor="w")
        probes = self.agent.memory.experiments
        if not probes:
            self.label(window, "No recorded terrain probes for this run.", color=MUTED).pack(
                anchor="w", pady=(6, 10))
            return
        self.label(window, "Paired measurements compare a terrain tile with a nominal tile.",
                   color=MUTED).pack(anchor="w", pady=(4, 9))
        body = tk.Frame(window, bg=PAPER)
        body.pack(fill="both", expand=True)
        columns = ("Generation", "Terrain", "Test energy", "Nominal energy", "Belief before",
                   "Belief after", "Evidence")
        table = ttk.Treeview(body, columns=columns, show="headings", height=12)
        scroll = ttk.Scrollbar(body, command=table.yview)
        table.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        table.pack(side="left", fill="both", expand=True)
        for name, width in zip(columns, (94, 70, 96, 126, 106, 96, 104)):
            table.heading(name, text=name)
            table.column(name, width=width, minwidth=55, anchor="center")
        table.tag_configure("changed", background="#e5f3ee")
        table.tag_configure("withheld", foreground=MUTED)
        signs = {None: "Unknown", -1: "Cheaper", 1: "Dearer"}
        for probe in probes:
            withheld = probe.get("evidence_withheld", False)
            before, after = probe["before"], probe["after"]
            tag = "withheld" if withheld else ("changed" if before != after else "")
            table.insert("", "end", values=(probe["stage"], probe["material"],
                                            f'{probe["treatment_energy"]:.2f}', f'{probe["control_energy"]:.2f}',
                                            signs[before], signs[after], "Withheld" if withheld else "Available"),
                         tags=(tag,))

    def draw_history(self):
        self.history.delete("all")
        checkpoints = self.summary["checkpoints"]
        points = []
        x_start, x_end = 42, 244
        for value in (0, 0.5, 1):
            y = 64 - value * 55
            self.history.create_line(x_start, y, x_end, y, fill=LINE)
            self.history.create_text(35, y, text=f"{value:.0%}", anchor="e", fill=MUTED, font=(MONO, -12))
        for index, item in enumerate(checkpoints):
            x = x_start + index * (x_end - x_start) / max(1, len(checkpoints) - 1)
            y = 64 - 55 * item["belief_accuracy"]
            points += [x, y]
            self.history.create_text(x, 77, text=str(item["generation"]), fill=MUTED, font=(MONO, -12))
        if len(points) >= 4:
            self.history.create_line(*points, fill=ACCENT, width=2)
        for x, y in zip(points[::2], points[1::2]):
            self.history.create_oval(x - 3, y - 3, x + 3, y + 3, fill=ACCENT, outline="")
        self.history.create_text(143, 91, text="Generation", fill=MUTED, font=(FONT, -12))
        probes = self.agent.memory.experiments
        count = sum(probe.get("evidence_withheld", False) for probe in probes)
        self.probe_summary.set(f"{len(probes)} measurements\n{count} withheld")
        final = checkpoints[-1]
        self.training.set(f'{final["belief_accuracy"]:.0%} final accuracy · '
                          f'{final["library_size"]} skills\n'
                          f'{final["twin_episodes"]:,} episodes · {final["primitive_steps"]:,} steps')

    def stop(self):
        self.playing = False
        self.play_button.configure(text="Play")
        if self.pending is not None:
            self.root.after_cancel(self.pending)
            self.pending = None

    def toggle(self):
        if not self.frames:
            return
        if self.playing:
            self.stop()
            return
        if self.index >= len(self.frames) - 1:
            self.seek(0)
        self.playing = True
        self.play_button.configure(text="Pause")
        self.advance()

    def advance(self):
        self.pending = None
        if self.index >= len(self.frames) - 1:
            self.stop()
            return
        self.seek(self.index + 1)
        if self.index == len(self.frames) - 1:
            self.stop()
            return
        factor = float(self.speed.get().rstrip("×"))
        self.pending = self.root.after(round(430 / factor), self.advance)

    def step(self, delta):
        self.stop()
        self.seek(self.index + delta)

    def scrub(self, value):
        if self.frames:
            self.stop()
            self.seek(round(float(value)), update_slider=False)

    def seek(self, index: int, *, update_slider=True):
        if not self.frames or self.world is None:
            return
        self.index = min(max(0, index), len(self.frames) - 1)
        if update_slider:
            self.position.set(self.index)
        _, _, tick, battery, action, skill = self.frames[self.index]
        self.details["Step"].set(f'{tick} / {self.result["steps"]}')
        self.details["Action"].set(action.title())
        self.details["Skill"].set(skill)
        self.details["Battery"].set(f"{battery:.2f} units")
        finished = self.index == len(self.frames) - 1
        self.back.state(["disabled" if self.index == 0 else "!disabled"])
        self.forward.state(["disabled" if finished else "!disabled"])
        self.details["Outcome"].set(("Goal reached" if self.result["success"] else "Goal missed")
                                    if finished else "In progress")
        self.draw()

    def draw(self):
        board = self.board
        board.delete("all")
        width, height = board.winfo_width(), board.winfo_height()
        if self.world is None:
            board.create_text(width / 2, height / 2, text="No saved episode selected", fill=MUTED,
                              font=("Segoe UI", 14))
            return
        size = self.world.scenario.size
        if width < 60 or height < 80:
            return
        cell = max(1, (min(width - 24, height - 44)) / size)
        left, top = (width - size * cell) / 2, (height - 24 - size * cell) / 2
        legend = (("●  Robot", ACCENT), ("◎  Goal", GOAL), ("◆  Obstacle", HAZARD), ("■  Wall", WALL))
        for index, (text, color) in enumerate(legend):
            board.create_text(width / 2 + (index - 1.5) * 95, height - 15,
                              text=text, fill=color, font=(FONT, -13))

        def center(point):
            x, y = point
            return left + (x + 0.5) * cell, top + (y + 0.5) * cell

        def marker(point, scale, **style):
            x, y = center(point)
            radius = cell * scale
            board.create_oval(x - radius, y - radius, x + radius, y + radius, **style)

        for x in range(size):
            for y in range(size):
                point = (x, y)
                material = self.world.terrain.get(point)
                fill = PAPER if material is None else TERRAINS[int(TERRAIN_ENERGY[material] > 1)]
                if point in self.world.walls:
                    fill = WALL
                px, py = center(point)
                half = cell / 2
                board.create_rectangle(px - half, py - half, px + half, py + half, fill=fill, outline=LINE)
        for track in self.world.tracks:
            points = [coordinate for point in track for coordinate in center(point)]
            board.create_line(*points, fill=HAZARD, dash=(3, 4), width=2)
        position, heading, tick, *_ = self.frames[self.index]
        points = [coordinate for frame in self.frames[:self.index + 1] for coordinate in center(frame[0])]
        if len(points) > 2:
            board.create_line(*points, fill=ACCENT, width=max(2, cell * 0.09), capstyle=tk.ROUND)
        marker(self.world.start, 0.12, outline=ACCENT, width=2, fill=PAPER)
        marker(self.world.goal, 0.24, outline=GOAL, width=2, fill="#c7efda")
        marker(self.world.goal, 0.10, outline=GOAL, width=2)
        for obstacle in self.world.occupied(tick):
            x, y = center(obstacle)
            r = cell * 0.27
            board.create_polygon(x-r, y, x, y-r, x+r, y, x, y+r, fill=HAZARD, outline=PAPER, width=1)
        marker(position, 0.31, fill=ACCENT, outline=PAPER, width=2)
        x, y = center(position)
        dx, dy = DIRECTIONS[heading]
        r = cell * 0.22
        board.create_polygon(x + r * dx, y + r * dy,
                             x - r * (dx + dy) / 2, y - r * (dy - dx) / 2,
                             x - r * (dx - dy) / 2, y - r * (dy + dx) / 2,
                             fill="white", outline="")


def open_studio(directory: Path, campaign: str = "") -> None:
    root = tk.Tk()
    Studio(root, directory, campaign)
    root.mainloop()
