"""Statistical tables for the paper's appendix, computed from the saved per-seed tables.

python -m research.contrasts          rewrite the generated tables in appendix.md and contrasts.csv
python -m research.contrasts --check  fail if they are out of date
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from functools import cache
import io
import json
from math import sqrt
from pathlib import Path
import re

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
BUDGETS = (("10,800", "1x_2u"), ("32,400", "3x_1u"))
OUTCOMES = {"accepted": "Accepted", "low": "Gain of 0 to 0.06, below the bar", "negative": "Negative gain",
            "starts": "Fewer than four eligible starts", "other": "Other (duplicate, contacts, few wins, no candidate)"}
ORIGINAL = ("Five arms", "Final", "MuJoCo")  # Studies planned before the MuJoCo results were known.
ENVIRONMENTS = (("hospital", "Hospital"), ("forest", "Forest"), ("ice", "Ice"), ("disaster", "Disaster"),
                ("unknown_planet", "Low gravity"))
SIMULATORS = (("fast", "Training simulator"), ("mujoco", "MuJoCo"))
# Contrasts on the source of the remaining gap: left and right learner, name, and whether the first 400 seeds count.
SEARCH_COST = (("unused_{}", "primitive_{}", "Search, steps stored − primitive", False),
               ("reuse_{}_off", "unused_{}", "Discovery, skills off − search, steps stored", False),
               ("discard_{}", "primitive_{}", "Search, steps discarded − primitive", True),
               ("unused_{}", "discard_{}", "Search, steps stored − steps discarded", True))


@cache
def columns(study, name="seeds"):
    with (RESULTS / study / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    return {key: np.array([float(row[key]) for row in rows]) for key in rows[0]}


def gap(study, left, right):
    """Paired differences in percentage points, one per training seed."""
    data = columns(study)
    return 100 * (data[left] - data[right])


def scaled(study, name="seeds"):
    """Percentages scaled before subtracting, as in the later studies' reports, so that exact ties round the same way."""
    data = {key: 100 * values for key, values in columns(study, name).items()}
    return lambda left, right: data[left] - data[right]


def planned():
    """Every contrast named as primary in a protocol: study, contrast, budget, family size and paired differences."""
    for left, right, name in (("shadow", "primitive", "Search only − primitive"),
                              ("reuse", "discovery", "Search steps stored − discovery"),
                              ("updates", "discovery", "Updates restored − discovery")):
        yield "Five arms", name, "10,800", 3, gap("mechanism", f"{left}_success", f"{right}_success")
    for study, folder, prefix in (("Final", "final", ""), ("MuJoCo", "crosscheck", "mujoco_")):
        for right, name in (("primitive", "Discovery − primitive"), ("unused", "Running − never running")):
            for steps, key in BUDGETS:
                yield study, name, steps, 4, gap(folder, f"{prefix}reuse_{key}_success", f"{prefix}{right}_{key}_success")
    difference = scaled("retest")
    for right, suffix, name in (("primitive", "", "Discovery − primitive"), ("reuse", "_off", "Skills on − off")):
        for steps, key in BUDGETS:
            before, after = (difference(f"{c}_reuse_{key}", f"{c}_{right}_{key}{suffix}")
                             for c in ("original_mujoco", "corrected"))
            yield "Retest", f"{name}, corrected", steps, 8, after
            yield "Retest", f"{name}, change", steps, 8, after - before
    difference = scaled("diagnosis")
    for condition, engine, name in (("slowed", "mujoco", "slowed MuJoCo"),
                                    ("quickened", "fast", "faster training simulator")):
        for steps, key in BUDGETS:
            before, after = (difference(f"{c}:reuse_{key}", f"{c}:reuse_{key}_off")
                             for c in (f"original_{engine}", condition))
            yield "Speed", f"Skills on − off, {name}", steps, 8, after
            yield "Speed", f"Skills on − off, {name}, change", steps, 8, after - before
    for suffix, name in (("", "full skills"), ("_off", "no skills")):
        for steps, key in BUDGETS:
            yield ("Stopping", f"Stoppable − {name}, MuJoCo", steps, 4,
                   difference(f"front_mujoco:reuse_{key}", f"original_mujoco:reuse_{key}{suffix}"))
    for engine, name in SIMULATORS:
        for steps, key in BUDGETS:
            yield ("Environments", f"Discovery − primitive, {name if engine == 'mujoco' else name.lower()}", steps, 4,
                   np.mean([difference(f"{e}_{engine}:reuse_{key}", f"{e}_{engine}:primitive_{key}")
                            for e, _ in ENVIRONMENTS], axis=0))
    difference = scaled("repeat")
    for left, right, name in (("given", "reuse", "Given repeats − discovery"),
                              ("given", "primitive", "Given repeats − primitive"),
                              ("reuse", "primitive", "Discovery − primitive")):
        for engine, simulator in SIMULATORS:
            for steps, key in BUDGETS:
                yield ("Repeats", f"{name}, {simulator if engine == 'mujoco' else simulator.lower()}", steps, 4,
                       difference(f"{engine}:{left}_{key}", f"{engine}:{right}_{key}"))
    new = columns("gap")["seed"] >= 1000
    for left, right, name, everyone in SEARCH_COST:
        yield "Search cost", name, "both", 4, search_cost("mujoco", left, right)[new | everyone]
    difference = scaled("gap", "reverse")
    for left, right, name in (("fewer", "primitive", "Fewer updates − primitive"),
                              ("shadow", "fewer", "Search, steps discarded − fewer updates")):
        yield "Reverse test", name, "10,800", 2, difference(f"{left}_success", f"{right}_success")


def search_cost(engine, left, right, budgets=BUDGETS):
    """Paired differences of the study on the remaining gap, averaged over the given budgets within each seed."""
    difference = scaled("gap")
    return np.mean([difference(f"{engine}:{left.format(key)}", f"{engine}:{right.format(key)}") for _, key in budgets], axis=0)


def bootstrap(values, *levels, statistic=None):
    """The studies' own percentile bootstrap: 20,000 resamples of whole seeds, NumPy seed 7294."""
    draws = np.random.default_rng(7294).choice(values, (20_000, len(values)))
    means = draws.mean(axis=1) if statistic is None else statistic(draws)
    return [tuple(np.quantile(means, [(1 - level) / 2, (1 + level) / 2])) for level in levels]


def middle_half(draws):
    return stats.trim_mean(draws, 0.25, axis=-1)


def sign_flip(values, draws=100_000, block=5_000):
    """Two-sided randomization p value: under no effect each paired difference could equally have the other sign."""
    rng, observed, hits = np.random.default_rng(7294), abs(values.sum()) - 1e-9, 0
    for _ in range(draws // block):
        signs = rng.integers(0, 2, (block, len(values)), dtype=np.int8) * 2.0 - 1
        hits += int((np.abs(signs @ values) >= observed).sum())
    return (hits + 1) / (draws + 1)


def holm(values):
    order, adjusted, running = np.argsort(values), np.empty(len(values)), 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(values) - rank) * values[index]))
        adjusted[index] = running
    return adjusted


def analyse(item):
    study, name, steps, family, values = item
    error, level = values.std(ddof=1) / sqrt(len(values)), 1 - 0.05 / family
    plain, wide = bootstrap(values, 0.95, level)
    spread = stats.t.ppf(0.975, len(values) - 1) * error
    return {"study": study, "contrast": name, "steps": steps, "seeds": len(values), "difference": values.mean(),
            "ci95": plain, "adjusted": wide, "adjusted_level": level, "sd": values.std(ddof=1),
            "t95": (values.mean() - spread, values.mean() + spread), "middle": middle_half(values),
            "middle95": bootstrap(values, 0.95, statistic=middle_half)[0], "p": sign_flip(values),
            "detectable": (stats.norm.ppf((1 + level) / 2) + stats.norm.ppf(0.8)) * error}


def number(value, signed=True):
    text = f"{value:{'+' if signed else ''}.1f}".replace("-", "−")
    return "0.0" if text in ("+0.0", "−0.0") else text


def span(pair, signed=True):
    return f"{number(pair[0], signed)} to {number(pair[1], signed)}"


def p_value(value):
    return "<0.001" if value < 0.001 else f"{value:.3f}"


def table(header, rows, words=1):
    """The first few columns hold words and align left. The rest hold numbers."""
    return "\n".join(f"| {' | '.join(map(str, row))} |" for row in (
        header, ["---"] * words + ["---:"] * (len(header) - words), *rows))


def rates():
    rows = []
    names = (("primitive", "Primitive"), ("reuse", "Discovery"), ("unused", "Discovery, skills never run"))
    for title, study, pattern in (("Final maps, training simulator", "final", "{}_success"),
                                  ("Cross-check maps, training simulator", "crosscheck", "fast_{}_success"),
                                  ("Cross-check maps, MuJoCo", "crosscheck", "mujoco_{}_success"),
                                  ("Cross-check maps, MuJoCo, corrected reading", "retest", "corrected_{}")):
        for arm, label in (*names, ("reactive", "Hand-written")):
            keys = [arm] * 2 if arm == "reactive" else [f"{arm}_{key}" for _, key in BUDGETS]
            if pattern.format(keys[0]) not in columns(study):
                continue
            cells = []
            for key in keys:
                values = 100 * columns(study)[pattern.format(key)]
                cells.append(f"{number(values.mean(), False)}% ({span(bootstrap(values, 0.95)[0], False)})")
            rows.append((title, label, *cells))
    return table(("Test", "Controller", "10,800 steps", "32,400 steps"), rows, words=2)


def outcome(proposal):
    if proposal.get("accepted"):
        return "accepted"
    evidence = proposal.get("validation")
    if evidence and evidence["difference"] <= 0.06:
        return "negative" if evidence["difference"] < 0 else "low"
    return "starts" if not evidence and not proposal.get("reason") else "other"


@cache
def discovery_stages(key):
    """The stages of every final-study discovery learner at one budget, in seed order."""
    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))["stages"]

    with ThreadPoolExecutor() as pool:
        records = list(pool.map(read, sorted((RESULTS / "final").glob(f"*_reuse_{key}.json"))))
    if len(records) != 400:
        raise ValueError("The raw final-study records are required")
    return records


def libraries(key):
    """Each learner's accepted skills as command sequences, and the indices blocked after the last stage."""
    return [([tuple(s["proposal"]["candidate"]["actions"]) for s in stages if s["proposal"].get("accepted")],
             {g["skill"] for g in stages[-1]["guard"] if g.get("blocked")}) for stages in discovery_stages(key)]


def skill_contents():
    """What the accepted skills were, and the skill effect by the kind of skill a learner could use."""
    names = {(1,) * 5: "Forward, five times", (1,) * 3: "Forward, three times"}
    columns_, effects = [], []
    difference = scaled("diagnosis")
    for steps, key in BUDGETS:
        learners = libraries(key)
        skills, usable = [s for owned, _ in learners for s in owned], [
            [s for i, s in enumerate(owned) if i not in blocked] for owned, blocked in learners]
        share = lambda count: f"{100 * count / len(skills):.0f}%"
        columns_.append([len(skills), share(sum(set(s) == {1} for s in skills)),
                         *(share(skills.count(s)) for s in names), share(sum(len(s) == 5 for s in skills)),
                         share(sum(len(blocked) for _, blocked in learners)), sum(map(bool, usable))])
        forward = np.array([bool(own) and all(set(s) == {1} for s in own) for own in usable])
        for label, chosen in (("Only forward repeats", forward), ("At least one other", np.array(list(map(bool, usable))) & ~forward)):
            cells = [difference(f"original_{e}:reuse_{key}", f"original_{e}:reuse_{key}_off")[chosen] for e, _ in SIMULATORS]
            effects.append((label, steps, chosen.sum(),
                            *(f"{number(v.mean())} ({span(bootstrap(v, 0.95)[0])})" for v in cells)))
    labels = ("Accepted skills", "Only the forward command", *names.values(), "Five commands long",
              "Blocked after the last training stage", "Learners with a usable skill")
    return (table(("Accepted skills, final study", "10,800 steps", "32,400 steps"), zip(labels, *columns_)),
            table(("Usable skills of a learner", "Steps", "Learners", "Skills on − off, training simulator",
                   "Skills on − off, MuJoCo"), effects, words=2))


def search_outcomes():
    """How each final-study search ended, and how large the resulting libraries were."""
    results = [[[outcome(stage["proposal"]) for stage in stages] for stages in discovery_stages(key)] for _, key in BUDGETS]
    totals = [Counter(o for run in r for o in run) for r in results]
    sizes = [Counter(run.count("accepted") for run in r) for r in results]
    rows = [(label, *(f"{100 * t[key] / t.total():.1f}%" for t in totals)) for key, label in OUTCOMES.items()]
    rows.append(("Mean skills per learner after six searches",
                 *(f"{sum(k * n for k, n in c.items()) / 400:.2f}" for c in sizes)))
    rows.append(("Learners with 0 / 1 / 2 / 3 or more skills", *(
        " / ".join(str(n) for n in (c[0], c[1], c[2], 400 - c[0] - c[1] - c[2])) for c in sizes)))
    return table(("Outcome of a search", "10,800 steps", "32,400 steps"), rows)


def retest():
    """The retest's planned readings, and what each condition did to every controller."""
    saved = json.loads((RESULTS / "retest/contrasts.json").read_text(encoding="utf-8"))
    gaps = [(name.capitalize(), steps, f"{number(r['original'])} ({span(r['original_ci95'])})",
             f"{number(r['corrected'])} ({span(r['corrected_adjusted'])})",
             f"{number(r['change'])} ({span(r['change_adjusted'])})")
            for name in ("discovery gap", "skill effect") for steps, key in BUDGETS
            for r in [saved[f"{name}@{key[0]}x"]]]
    names = (("primitive", "", "Primitive"), ("reuse", "", "Discovery"), ("reuse", "_off", "Discovery, skills off"),
             ("unused", "", "Discovery, skills never run"))
    arms = []
    for arm, suffix, label in names:
        for steps, key in BUDGETS:
            cells = [saved[f"{condition}:{arm}_{key}{suffix}"] for condition in ("corrected", "uncapped", "swapped")]
            arms.append((label, steps, *(f"{number(c['change'])} ({span(c['ci95'])}), {100 * c['flipped']:.0f}%"
                                         for c in cells)))
    return (table(("Gap in MuJoCo", "Steps", "Original reading (95%)", "Corrected (adjusted)", "Change (adjusted)"), gaps, words=2),
            table(("Controller", "Steps", "Corrected, MuJoCo", "Cap removed, MuJoCo",
                   "Wrong reading, training simulator"), arms, words=2))


def diagnosis():
    """The three later tests of the MuJoCo loss, as saved by their report."""
    folder = RESULTS / "diagnosis"
    saved, data = json.loads((folder / "contrasts.json").read_text(encoding="utf-8")), columns("diagnosis")
    difference = scaled("diagnosis")

    def cell(result):
        return f"{number(result['difference'])} ({span(result['ci95'])})"

    speed, stopping, environments = [], [], []
    for condition, engine, name in (("slowed", "mujoco", "MuJoCo, slowed"),
                                    ("quickened", "fast", "Training simulator, faster")):
        for steps, key in BUDGETS:
            before = difference(f"original_{engine}:reuse_{key}", f"original_{engine}:reuse_{key}_off")
            now, change = (saved[f"{condition}:{part}@{key[0]}x"] for part in ("skill effect", "change"))
            speed.append((name, steps, saved[f"{condition}:reading@{key[0]}x"].split(" (")[0],
                          f"{number(before.mean())} ({span(bootstrap(before, 0.95)[0])})",
                          *(f"{number(r['difference'])} ({span(r['adjusted'])})" for r in (now, change))))
    for rule, name in (("front", "Close to an obstacle"), ("every", "After every command")):
        for engine, simulator in SIMULATORS:
            for steps, key in BUDGETS:
                count = saved["totals"][f"{rule}_{engine}:reuse_{key}"]
                stopping.append((name, simulator, steps, *(cell(saved[f"{rule}_{engine}:minus {other}@{key[0]}x"])
                                                           for other in ("full", "off", "primitive")),
                                 f"{100 * count['stops'] / count['option_calls']:.0f}%"))
    for environment, name in (*ENVIRONMENTS, ("environments", "Mean of five")):
        for engine, simulator in SIMULATORS:
            for steps, key in BUDGETS:
                members = [environment] if environment != "environments" else [e for e, _ in ENVIRONMENTS]
                levels = [np.mean([(100 * data[f"{e}_{engine}:{arm}"]).mean() for e in members])
                          for arm in (f"primitive_{key}", f"reuse_{key}", "reactive")]
                environments.append((name, simulator, steps, *(f"{number(x, False)}%" for x in levels),
                                     *(cell(saved[f"{environment}_{engine}:{part}@{key[0]}x"])
                                       for part in ("discovery gap", "skill effect"))))
    return (table(("Condition", "Steps", "Planned reading", "Original speed (95%)", "Changed speed (adjusted)", "Change (adjusted)"),
                  speed, words=3),
            table(("Skills end", "Simulator", "Steps", "Minus full skills", "Minus no skills", "Minus primitive", "Ended early"),
                  stopping, words=2),
            table(("Environment", "Simulator", "Steps", "Primitive", "Discovery", "Hand-written", "Discovery − primitive",
                   "Skills on − off"), environments, words=2))


def repeats():
    """Success of the learners trained on new seeds, and what their skills did in the same policies."""
    saved = json.loads((RESULTS / "repeat/contrasts.json").read_text(encoding="utf-8"))
    data, difference = columns("repeat"), scaled("repeat")

    def rate(name):
        values = 100 * data[name]
        return f"{number(values.mean(), False)}% ({span(bootstrap(values, 0.95)[0], False)})"

    def effect(left, right):
        values = difference(left, right)
        return f"{number(values.mean())} ({span(bootstrap(values, 0.95)[0])})"

    learners, effects = [], []
    for arm, name in (("primitive", "Primitive"), ("reuse", "Discovery"), ("given", "Given repeats")):
        for steps, key in BUDGETS:
            shares = [saved["totals"][f"{engine}:{arm}_{key}"] for engine, _ in SIMULATORS]
            learners.append((name, steps, *(rate(f"{engine}:{arm}_{key}") for engine, _ in SIMULATORS),
                             *(f"{100 * s['skill_steps'] / s['steps']:.0f}%" for s in shares)))
            if arm != "primitive":
                effects += [(name, simulator, steps, effect(f"{engine}:{arm}_{key}", f"{engine}:{arm}_{key}_off"),
                             effect(f"{engine}:{arm}_{key}_off", f"{engine}:primitive_{key}"))
                            for engine, simulator in SIMULATORS]
    learners.append(("Hand-written", "none", *(rate(f"{engine}:reactive") for engine, _ in SIMULATORS), "none", "none"))
    return (table(("Controller", "Steps", "Training simulator", "MuJoCo", "Inside skills, training simulator",
                   "Inside skills, MuJoCo"), learners, words=2),
            table(("Policies", "Simulator", "Steps", "Skills on − off", "Skills off − primitive"), effects, words=2))


def remaining_gap():
    """Success with single commands only, and the planned contrasts by budget and simulator, over all 800 seeds."""
    data = columns("gap")

    def cell(values, signed=True):
        return f"{number(values.mean(), signed)}{'' if signed else '%'} ({span(bootstrap(values, 0.95)[0], signed)})"

    learners = [(name, steps, *(cell(100 * data[f"{engine}:{arm.format(key)}"], False) for engine, _ in SIMULATORS))
                for arm, name in (("primitive_{}", "Primitive"), ("reuse_{}_off", "Discovery, skills off"),
                                  ("unused_{}", "Search, steps stored"), ("discard_{}", "Search, steps discarded"))
                for steps, key in BUDGETS]
    effects = [(name, simulator, *(cell(search_cost(engine, left, right, budgets))
                                   for budgets in (BUDGETS[:1], BUDGETS[1:], BUDGETS)))
               for left, right, name, _ in SEARCH_COST for engine, simulator in SIMULATORS]
    return (table(("Learner", "Steps", "Training simulator", "MuJoCo"), learners, words=2),
            table(("Contrast", "Simulator", "10,800 steps", "32,400 steps", "Mean"), effects, words=2))


def tables():
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(analyse, planned()))
    for row, value in zip(rows, holm(np.array([row["p"] for row in rows]))):
        row["holm"] = value
    generated = {"rates": rates(), "search": search_outcomes()}
    for prefix, chosen in (("", [r for r in rows if r["study"] in ORIGINAL]),
                           ("later ", [r for r in rows if r["study"] not in ORIGINAL])):
        generated[f"{prefix}contrasts"] = table(
            ("Study", "Planned contrast", "Steps", "Seeds", "Difference", "95% interval", "Adjusted interval"),
            [(r["study"], r["contrast"], r["steps"], r["seeds"], number(r["difference"]), span(r["ci95"]),
              span(r["adjusted"])) for r in chosen], words=2)
        generated[f"{prefix}robustness"] = table(
            ("Study", "Planned contrast", "Steps", "SD", "Detectable", "t interval, 95%", "Middle half, 95%", "p", "Holm p"),
            [(r["study"], r["contrast"], r["steps"], number(r["sd"], False), number(r["detectable"], False),
              span(r["t95"]), f"{number(r['middle'])} ({span(r['middle95'])})", p_value(r["p"]), p_value(r["holm"]))
             for r in chosen], words=2)
    stream = io.StringIO()
    fields = ("study", "contrast", "steps", "seeds", "difference", "sd", "detectable", "p", "holm", "adjusted_level")
    pairs = ("ci95", "adjusted", "t95", "middle95")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow([*fields, "middle", *(f"{name}_{end}" for name in pairs for end in ("low", "high"))])
    for r in rows:
        writer.writerow([f"{v:.6g}" if isinstance(v, float) else v for v in (
            *(r[f] for f in fields), r["middle"], *(x for name in pairs for x in r[name]))])
    generated["skills"], generated["skill types"] = skill_contents()
    generated["retest gaps"], generated["retest arms"] = retest()
    generated["speed"], generated["stopping"], generated["environments"] = diagnosis()
    generated["repeat rates"], generated["repeat effects"] = repeats()
    generated["gap rates"], generated["gap effects"] = remaining_gap()
    return generated, stream.getvalue()


def fill(text, generated):
    for name, content in generated.items():
        text, count = re.subn(rf"(<!-- {name} -->\n\n).*?(\n\n<!-- end -->)",
                              lambda m: m[1] + content + m[2], text, flags=re.S)
        if count != 1:
            raise ValueError(f"The appendix needs exactly one {name} table")
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    generated, data = tables()
    appendix, sheet = HERE / "appendix.md", HERE / "contrasts.csv"
    text = appendix.read_text(encoding="utf-8")
    filled = fill(text, generated)
    if args.check:
        if filled != text or sheet.read_text(encoding="utf-8") != data:
            raise SystemExit("The appendix tables are out of date. Run python -m research.contrasts")
        print("Appendix tables match the saved results")
        return
    appendix.write_text(filled, encoding="utf-8", newline="\n")
    sheet.write_text(data, encoding="utf-8", newline="\n")
    print(f"Wrote {len(generated)} tables to {appendix.name} and {sheet.name}")


if __name__ == "__main__":
    main()
