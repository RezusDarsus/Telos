"""Generate a 90-second silent walkthrough from the original warehouse replication."""
from functools import lru_cache
import csv
import json
from math import cos, sin, isclose
from pathlib import Path
from statistics import mean
import subprocess

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont
import torch

from embodied.environment import ACTION_NAMES
from embodied.learning import Learner
from embodied.worlds import build_world, LIDAR_ANGLES

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "results" / "embodied-replication"
RUN = ROOT / "lifelong_s20"
FPS, S = 24, 2
INK, TEAL, QUIET, LINE = "#202A28", "#006B5E", "#53605B", "#C9CEC8"
PAPER, FIELD, ORANGE = "#FAFBF7", "#EFEFEA", "#B5491D"


def read(name):
    return json.loads((RUN / name).read_text(encoding="utf8"))


def evidence():
    torch.set_num_threads(1)
    episodes = read("evaluation.json")["5"]["warehouse"]
    chosen = next(r for r in read("replays.json") if r["checkpoint"] == "warehouse return")
    failed = next(e for e in episodes if not e["success"])
    policy = Learner.load(RUN / "final.pt")
    other = policy.episode("warehouse", failed["scenario_seed"],
                           read("summary.json")["hint_memory"]["warehouse"], capture=True)
    traces = [chosen, {**other, "scenario_seed": failed["scenario_seed"]}]
    for trace in traces:
        source = next(e for e in episodes if e["scenario_seed"] == trace["scenario_seed"])
        for key in ("success", "steps", "contacts", "goal_distance", "option_calls", "reward"):
            if not isclose(source[key], trace[key], abs_tol=1e-8):
                raise ValueError(f"Trace disagrees with the recorded evaluation for {key}")
    with (ROOT / "checkpoints.csv").open(encoding="utf8") as stream:
        values = {(int(r["seed"]), r["regime"]): float(r["warehouse_success"])
                  for r in csv.DictReader(stream) if r["stage"] == "5"}
    if (chosen["scenario_seed"], failed["scenario_seed"]) != (30170004, 30170003):
        raise ValueError("The selected episodes have changed. Review the captions.")
    if chosen["skills"] != [[1, 1, 6, 1, 1]] or chosen["contacts"] or other["contacts"] != 12:
        raise ValueError("The option or contact history changed. Review the captions.")
    if sum(e["success"] for e in episodes) != 6 or len(episodes) != 10:
        raise ValueError("The seed-20 replication changed.")
    expected = {"lifelong": .38, "primitive": .52, "reset": .14}
    for regime, score in expected.items():
        if not isclose(mean(values[s, regime] for s in range(20, 25)), score):
            raise ValueError("The replication changed. Review summary numbers.")
    return traces, episodes, values


@lru_cache(None)
def font(size, face):
    for name in {"regular": ("segoeui", "DejaVuSans"), "bold": ("seguisb", "DejaVuSans-Bold"),
                 "mono": ("consola", "DejaVuSansMono")}[face]:
        try:
            return ImageFont.truetype(name + ".ttf", size * S)
        except OSError:
            pass
    raise RuntimeError("Install Segoe UI + Consolas, or DejaVu Sans + Mono.")


class Page:
    def __init__(self, chapter, title):
        self.image = Image.new("RGB", (1280*S, 720*S), FIELD)
        self.d = ImageDraw.Draw(self.image)
        self.text(56, 43, "ZER", 26, face="bold")
        self.text(128, 44, "Navigation research", 19, QUIET)
        self.text(1224, 44, chapter, 19, QUIET, "mono", "rm")
        self.line([(56, 78), (1224, 78)])
        self.text(56, 122, title, 40, face="bold")

    def text(self, x, y, label, size=20, color=INK, face="regular", anchor="lm"):
        self.d.text((x*S, y*S), str(label), fill=color, font=font(size, face), anchor=anchor)

    def line(self, points, color=LINE, width=1):
        self.d.line([(x*S, y*S) for x, y in points], color, width=round(width*S), joint="curve")

    def rectangle(self, box, color):
        self.d.rectangle(tuple(v*S for v in box), color)

    def dot(self, x, y, radius, fill, edge=None):
        self.d.ellipse(((x-radius)*S, (y-radius)*S, (x+radius)*S, (y+radius)*S),
                       fill=fill, outline=edge, width=2*S)

    def note(self, sentence, detail):
        self.line([(56, 611), (1224, 611)])
        self.text(56, 644, sentence, 24, face="bold")
        self.text(56, 682, detail, 19, QUIET)

    def result(self):
        return self.image.resize((1280, 720), Image.Resampling.LANCZOS)

    def scene(self, trace, n, left, top, k):
        f = trace["frames"][n]
        def xy(x, y):
            return left + k*x, top + k*(10-y)
        self.rectangle((*xy(0, 10), *xy(14, 0)), PAPER)
        for col in range(15):
            self.line([xy(col, 0), xy(col, 10)], "#DDE4DD")
        for row in range(11):
            self.line([xy(0, row), xy(14, row)], "#DDE4DD")
        for x1, y1, x2, y2 in f["walls"]:
            self.rectangle((*xy(x1, y2), *xy(x2, y1)), "#35423F")
        for a, b, r, _ in f["actors"]:
            x, y = xy(a, b)
            self.dot(x, y, r*k, "#F6DFCE", ORANGE)
            self.d.polygon([(S*(x+dx*k), S*(y+dy*k)) for dx, dy in
                            ((0, -.19), (.19, 0), (0, .19), (-.19, 0))], ORANGE)
        x, y = xy(*f["charger"])
        self.dot(x, y, .63*k, "#F8EABB", "#906E14")
        self.text(x, y, "+", 24, "#906E14", "bold", "mm")
        x, y = xy(*f["goal"])
        self.dot(x, y, .66*k, "#D6EAE0", TEAL)
        self.dot(x, y, .3*k, PAPER, TEAL)
        self.dot(x, y, .1*k, TEAL)
        trail = [xy(v["x"], v["y"]) for v in trace["frames"][:n+1]]
        self.line(trail, TEAL, 4)
        x, y = trail[-1]
        yaw = f["yaw"]
        sensor_range = build_world("warehouse", trace["scenario_seed"]).sensor_range
        for angle, reading in zip(LIDAR_ANGLES, f["sensors"][-7:]):
            distance = k*sensor_range*reading
            for i in range(0, int(distance), 8):
                self.line([(x+j*cos(angle+yaw), y-j*sin(angle+yaw))
                           for j in (i, min(i+4, distance))], "#477F75", 1.5)
        self.dot(x, y, .27*k, TEAL, PAPER)
        self.d.polygon([((x+k*(a*cos(yaw)-b*sin(yaw)))*S, (y-k*(a*sin(yaw)+b*cos(yaw)))*S)
                        for a, b in ((.18, 0), (-.1, .12), (-.06, 0), (-.1, -.12))], PAPER)


def replay(trace, n, success):
    f = trace["frames"][n]
    p = Page("02   /   Selected success" if success else "03   /   Selected failure", "Warehouse return")
    p.text(1224, 125, f"lifelong_s20   /   map {trace['scenario_seed']}", 20, QUIET, "mono", "rm")
    p.scene(trace, n, 70, 171, 42)
    p.text(722, 192, "Robot state", 25, face="bold")
    for i, (k, v) in enumerate((
        ("Step", f"{n:02d} / {trace['steps']}"),
        ("Action", "Ready" if f["action"] is None else ACTION_NAMES[f["action"]].capitalize()),
        ("Discovered sequence", "Active" if f["skill"] is not None else "Inactive"),
        ("Speed", f"{f['speed']:.2f} m/s"),
        ("Battery", f"{f['battery']:.0%}"),
        ("Contacts", f["contacts"]))):
        p.text(722, 236+34*i, k, 20, QUIET)
        p.text(1216, 236+34*i, v, 21, ORANGE if k == "Contacts" and v else INK, "mono", "rm")
    p.line([(722, 436), (1216, 436)])
    p.text(722, 464, "Distance to goal", 20, QUIET)
    p.text(1216, 464, f"{f['goal_distance']:.2f} m", 21, TEAL, "mono", "rm")
    points = [(724+490*i/trace["steps"], 561-5.5*s["goal_distance"]) for i,s in enumerate(trace["frames"])]
    p.line([(724, 561), (1214, 561)])
    p.line(points, "#B2C1BB", 2)
    p.line(points[:n+1], TEAL, 3)
    p.dot(*points[n], 5, TEAL)
    p.text(724, 581, "Start", 16, QUIET)
    p.text(1216, 581, "End", 16, QUIET, anchor="rm")
    if n == trace["steps"]:
        if success:
            p.note("The robot reaches the goal without contact.",
                   "It finishes inside the 0.66 m goal radius. This run was selected for its high reward.")
        else:
            p.note("The twelfth contact ends the episode with 4.44 m still to go.",
                   "The policy is unchanged. This is the first unsuccessful map in the same evaluation set.")
    elif success:
        p.note("The robot uses its learned sequence once, then steers with individual commands.",
               "Teal marks its path. Dashed rays show lidar readings. Orange circles are moving machinery.")
    elif n < 19:
        p.note("On another map, the same policy calls its sequence twice.",
               "The warehouse layout and machinery motion vary with the map seed.")
    elif n < 36:
        p.note("Contacts accumulate while progress stalls.",
               "The distance stays near 7.27 m. The simulator ends a run after 12 contacts.")
    else:
        p.note("The robot moves again, with one contact left before termination.",
               "The record shows where it stalled. It does not identify which decision caused the failure.")
    return p.result()


def slides(traces, episodes, values):
    p = Page("01   /   Research question", "Do learned motion sequences help a robot return home?")
    p.scene(traces[0], 30, 56, 171, 42)
    p.text(720, 226, "The warehouse test", 31, face="bold")
    for i, line in enumerate(("Train a mobile robot in a warehouse.", "Continue training in five other settings.",
                              "Then bring it back to the original maps", "without further training.")):
        p.text(720, 299+i*39, line, 23, QUIET)
    p.note("The test measures how much the robot retains.", "Continuous navigation simulation   /   Original five-seed replication   /   No physical robot")
    yield p.result(), 7
    p = Page("01   /   Method", "A learned sequence groups five motor commands")
    for i, cmd in enumerate(traces[0]["skills"][0]):
        x = 56+i*237
        p.rectangle((x, 229, x+214, 390), PAPER)
        p.text(x+16, 263, f"0{i+1}", 20, QUIET, "mono")
        p.text(x+16, 325, ACTION_NAMES[cmd].capitalize(), 30, TEAL, "bold")
        p.line([(x, 389), (x+214, 389)], TEAL, 3)
    p.text(56, 465, "The robot mined short action sequences from its own experience.", 26)
    p.text(56, 508, "It tested candidates on separate maps before adding them to its library.", 26)
    p.note("Two selected episodes show how one frozen policy behaves.", "Policy lifelong_s20   /   Warehouse return   /   Step-by-step playback slowed for inspection")
    yield p.result(), 8
    for good, trace in zip((True, False), traces):
        count = trace["steps"]
        for n in range(count):
            yield replay(trace, n, good), (round((n+1)*17*FPS/count)-round(n*17*FPS/count))/FPS
        yield replay(trace, count, good), 4
    p = Page("04   /   All warehouse maps", "This policy succeeded on six of ten maps")
    for i, row in enumerate(episodes):
        x = 58+i*117
        ok = row["success"]
        color = TEAL if ok else ORANGE
        p.text(x+52, 243, str(row["scenario_seed"])[-2:], 23, QUIET, "mono", "mm")
        p.rectangle((x, 280, x+104, 362), color)
        p.text(x+52, 321, "Goal" if ok else "Miss", 22, PAPER, "bold", "mm")
        if row["scenario_seed"] in {r["scenario_seed"] for r in traces}:
            p.line([(x, 374), (x+104, 374)], INK, 4)
    p.text(56, 434, "Map numbers show the final two digits of each seed. Underlines mark the two replays.", 22, QUIET)
    p.text(56, 519, "All ten outcomes come from a single trained policy.", 29, face="bold")
    p.note("A second comparison asks whether learned sequences helped across training runs.",
           "The experiment paired each training seed with a continual learner using individual actions only.")
    yield p.result(), 10
    p = Page("05   /   Paired comparison", "The result varied across training seeds")
    p.text(56, 187, "Warehouse return success   /   10 maps per seed and policy", 21, QUIET)
    for x, title, color in ((56,"Training seed",QUIET),(284,"With sequences",TEAL),(694,"Individual actions only",INK),(1110,"Difference",QUIET)):
        p.text(x, 251, title, 20, color, "bold")
    for i, seed in enumerate(range(20,25)):
        y = 304+i*60
        a, b = values[seed, "lifelong"], values[seed, "primitive"]
        p.line([(56, y-26), (1224, y-26)])
        p.text(56, y, seed, 22, INK, "mono")
        for x, value, color in ((284,a,TEAL),(694,b,INK)):
            p.rectangle((x, y-9, x+245, y+9), "#DDE2DC")
            if value:
                p.rectangle((x, y-9, x+245*value, y+9), color)
            p.text(x+264, y, f"{value:.0%}", 22, color, "mono")
        p.text(1214, y, f"{100*(a-b):+.0f} pp", 22, INK, "mono", "rm")
    p.note("Across five pairs, mean success was 38% with sequences and 52% with individual actions.",
           "The reset control scored 14%. Differences between the two continual learners are in percentage points.")
    yield p.result(), 7

    for study, keys, expected, number, name, detail, labels, headline, takeaway in (
        ("followup", ("enabled_success","masked_success"), ("50.0%", "49.6%"), 5,
         "06   /   Frozen policies", "Five original policies   /   500 new paired scenarios   /   Same weights",
         ("Sequences enabled", "Sequences disabled"),
         "Disabling sequences barely changed mean success.",
         "The difference was +0.4 percentage points. Only five training seeds inform this comparison."),
        ("matched-training", ("lifelong_success", "primitive_success"), ("21.5%", "37.6%"), 46,
         "07   /   Matched training", "46 new training pairs   /   10,800 simulator steps per policy   /   10 maps per pair",
         ("Sequence discovery", "Individual actions only"),
         "Individual actions won under this training budget.",
         "Discovery used part of the same step budget, leaving fewer steps for navigation practice."),
    ):
        with (ROOT.parent / study / "seeds.csv").open(encoding="utf8") as stream:
            rows = list(csv.DictReader(stream))
        rates = [mean(float(row[key]) for row in rows) for key in keys]
        if len(rows) != number or tuple(f"{v:.1%}" for v in rates) != expected:
            raise ValueError(f"Review the final captions for {study}")
        p = Page(name, headline)
        p.text(56, 194, detail, 22, QUIET)
        p.text(56, 269, "Warehouse return success", 24, face="bold")
        for i,(label,rate) in enumerate(zip(labels,rates)):
            y=350+i*94
            p.text(56,y,label,24)
            p.rectangle((388,y-17,1098,y+17),"#DBE0DA")
            p.rectangle((388,y-17,388+710*rate,y+17),TEAL if i==0 else INK)
            p.text(1220,y,f"{rate:.1%}",30,INK,"mono","rm")
        p.text(388,495,"0%",18,QUIET)
        p.text(1098,495,"100%",18,QUIET,anchor="rm")
        p.note(takeaway, f"Source   /   results/{study}/seeds.csv   /   Simulated warehouse navigation")
        yield p.result(), 8


def main():
    sources = evidence()
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-f", "rawvideo",
               "-s", "1280x720", "-pix_fmt", "rgb24", "-r", str(FPS), "-i", "-", "-an",
               "-c:v", "libx264", "-threads", "2", "-crf", "16", "-preset", "veryfast",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(HERE / "demo.mp4")]
    frames = 0
    with subprocess.Popen(command, stdin=subprocess.PIPE) as ffmpeg:
        for image, duration in slides(*sources):
            packed = image.tobytes()
            for _ in range(round(duration * FPS)):
                ffmpeg.stdin.write(packed)
                frames += 1
        ffmpeg.stdin.close()
        if ffmpeg.wait() or frames != 90*FPS:
            raise RuntimeError("Render failed or duration changed")
    print(f"Verified source records and rendered {frames} frames at {FPS} fps")


if __name__ == "__main__":
    main()
