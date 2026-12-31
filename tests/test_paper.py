"""Tie the numbers quoted in the working paper to the saved per-seed tables."""

from importlib.util import find_spec
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


def number(value, signed=False):
    """Round as the study reports do, which the paper quotes."""
    return f"{value:{'+' if signed else ''}.1f}".replace("-", "\u2212")


@unittest.skipUnless(all(find_spec(name) for name in ("numpy", "torch", "gymnasium")),
                     "The embodied environment is required to reproduce the intervals")
class PaperNumbers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = (ROOT / "research/paper.md").read_text(encoding="utf-8")

    def quoted(self, *phrases):
        for phrase in phrases:
            self.assertIn(phrase, self.text)

    def adjusted(self, values, contrasts):
        from embodied.mechanism import interval

        return " to ".join(number(x, True) for x in interval(values, 1 - .05 / contrasts))

    def test_five_arm_contrasts(self):
        from research.figures import gap, seed_columns

        columns = seed_columns("mechanism")
        for left, right, phrase in (("shadow", "primitive", "trailed primitive learning by {} points"),
                                    ("discovery", "primitive", "Full discovery trailed by {}"),
                                    ("updates", "discovery", "gained {} points"),
                                    ("reuse", "discovery", "gained {} (adjusted")):
            self.quoted(phrase.format(number(abs(gap(columns, f"{left}_success", f"{right}_success")[0]))))
        for left, right in (("shadow", "primitive"), ("updates", "discovery"), ("reuse", "discovery")):
            values = [a - b for a, b in zip(columns[f"{left}_success"], columns[f"{right}_success"])]
            self.quoted(self.adjusted(values, 3))

    def test_final_rates_and_contrasts(self):
        from statistics import mean
        from research.figures import seed_columns

        columns = seed_columns("final")
        keys = ("1x_2u", "3x_1u")
        for name, arm in (("Primitive only", "primitive"), ("Discovery", "reuse"),
                          ("Discovery, skills never run", "unused")):
            rates = " | ".join(number(mean(columns[f"{arm}_{key}_success"])) + "%" for key in keys)
            self.quoted(f"| {name} | {rates} |")
        for right in ("primitive", "unused"):
            for key in keys:
                values = [a - b for a, b in zip(columns[f"reuse_{key}_success"], columns[f"{right}_{key}_success"])]
                self.quoted(self.adjusted(values, 4))

    @unittest.skipUnless(find_spec("scipy"), "The appendix statistics need SciPy")
    def test_skill_contents(self):
        from embodied.environment import ACTION_NAMES
        from research.contrasts import BUDGETS, libraries

        self.assertEqual(ACTION_NAMES[1], "forward")
        found = []
        for _, key in BUDGETS:
            skills = [s for owned, _ in libraries(key) for s in owned]
            self.assertEqual(max(set(skills), key=skills.count), (1,) * 5)
            found.append(f"{100 * sum(set(s) == {1} for s in skills) / len(skills):.0f}% of {len(skills)}")
        self.quoted(f"{found[0]} at the smaller budget and {found[1]} at the larger one")

    def test_mujoco_contrasts(self):
        from research.figures import seed_columns

        columns = seed_columns("crosscheck")
        for right, key in (("primitive", "1x_2u"), ("primitive", "3x_1u"), ("unused", "3x_1u")):
            values = [a - b for a, b in zip(columns[f"mujoco_reuse_{key}_success"],
                                            columns[f"mujoco_{right}_{key}_success"])]
            self.quoted(self.adjusted(values, 4))

    def test_skills_switched_off(self):
        from research.figures import gap, seed_columns

        columns = seed_columns("masked-transfer")
        for steps, key in (("10,800", "1x_2u"), ("32,400", "3x_1u")):
            on, plain = ([gap(columns, f"{engine}_reuse_{key}_{left}", f"{engine}_reuse_{key}_{right}")
                          for engine in ("fast", "mujoco")]
                         for left, right in (("enabled", "masked"), ("primitive", "masked")))
            self.quoted(f"| {steps} steps | {number(on[0][0], True)} | {number(on[1][0], True)} |")
            self.assertTrue(on[0][1] > 0 > on[1][2])
            self.quoted(*(f"({number(low)} to {number(high)})" for _, low, high in plain))

    def test_retest(self):
        import csv
        import json

        saved = json.loads((ROOT / "results/retest/contrasts.json").read_text(encoding="utf-8"))
        for name, gap in (("Discovery − primitive", "discovery gap"), ("Skills on − off", "skill effect")):
            for steps, budget in (("10,800", "1x"), ("32,400", "3x")):
                row = saved[f"{gap}@{budget}"]
                self.assertIn("No support", row["reading"])
                cells = [f"{number(row[key], True)} ({' to '.join(number(x, True) for x in row[f'{key}_adjusted'])})"
                         for key in ("corrected", "change")]
                self.quoted(f"| {name}, {steps} steps | {number(row['original'], True)} | {' | '.join(cells)} |")
        cells = [row for key, row in saved.items() if key.startswith("corrected:")]
        self.assertEqual(len(cells), 8)
        for key, scale, phrase in (("change", -1, "fell by {:.1f} to {:.1f} points"),
                                   ("flipped", 100, "outcome of {:.0f}% to {:.0f}% of attempts")):
            values = [scale * row[key] for row in cells]
            self.quoted(phrase.format(min(values), max(values)))
        # Holm correction of the one fragile result, over the original contrasts and then over all of them.
        with (ROOT / "research/contrasts.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        fragile = next(r for r in rows if (r["study"], r["contrast"], r["steps"]) ==
                       ("Final", "Running − never running", "10,800"))
        original = [float(r["p"]) for r in rows if r["study"] in ("Five arms", "Final", "MuJoCo")]
        later = float(fragile["p"]) * sum(p >= float(fragile["p"]) for p in original)
        self.assertEqual((len(original), len(rows)), (11, 53))
        self.quoted(f"p = {later:.2f} over the eleven", f"p = {float(fragile['holm']):.2f} once the 42")
        speed = next(r for r in rows if (r["contrast"], r["steps"]) == ("Skills on − off, slowed MuJoCo, change", "32,400"))
        self.quoted(f"p = {float(speed['holm']):.2f} after correction over all {len(rows)}")

    def test_speed_stopping_and_other_environments(self):
        import csv
        import json

        import numpy as np

        saved = json.loads((ROOT / "results/diagnosis/contrasts.json").read_text(encoding="utf-8"))
        with (ROOT / "results/diagnosis/seeds.csv").open(encoding="utf-8", newline="") as stream:
            table = list(csv.DictReader(stream))

        def rate(name):
            return np.array([100 * float(row[name]) for row in table])

        def span(pair, signed=True):
            return " to ".join(number(x, signed) for x in pair)

        self.assertEqual(saved["speed:overall"], "Speed contributes to the skill loss")
        shares, shift = [], {}
        for condition, engine, name in (("slowed", "mujoco", "Slower MuJoCo robot"),
                                        ("quickened", "fast", "Faster training robot")):
            for steps, budget, key in (("10,800", "1x", "1x_2u"), ("32,400", "3x", "3x_1u")):
                effect = {e: (rate(f"original_{e}:reuse_{key}") - rate(f"original_{e}:reuse_{key}_off")).mean()
                          for e in ("fast", "mujoco")}
                now, change = (saved[f"{condition}:{part}@{budget}"] for part in ("skill effect", "change"))
                cells = [f"{number(r['difference'], True)} ({span(r['adjusted'])})" for r in (now, change)]
                self.quoted(f"| {name}, {steps} steps | {number(effect[engine], True)} | {' | '.join(cells)} |")
                shift[budget] = effect["fast"] - effect["mujoco"]
                shares.append(100 * abs(change["difference"]) / shift[budget])
        self.quoted(f"by {number(shift['1x'])} points at the smaller budget and {number(shift['3x'])} at the larger",
                    f"between {min(shares):.0f}% and {max(shares):.0f}% of that difference")
        self.quoted("span \u221212% to 54%")
        for budget, reading in (("1x", "Repairs the loss"), ("3x", "Repairs part of the loss")):
            change, effect = saved[f"front:change@{budget}"], saved[f"front:effect@{budget}"]
            self.assertEqual(saved[f"front:reading@{budget}"], reading)
            self.quoted(span(change["adjusted"]), f"({'adjusted ' * (budget == '1x')}{span(effect['adjusted'])})")
            full, off = (saved[f"every_mujoco:minus {other}@{budget}"] for other in ("full", "off"))
            self.quoted(span(full["ci95"], False), f"{number(off['difference'], True)} ({span(off['ci95'])})")
            pooled = saved[f"environments_mujoco:discovery gap@{budget}"]
            self.assertEqual(number(pooled["difference"]), "\u22122.8")
            self.quoted(span(pooled["adjusted"]))
        with (ROOT / "research/figures/diagnosis.csv").open(encoding="utf-8", newline="") as stream:
            drawn = {(r["condition"], r["steps"]): r for r in csv.DictReader(stream)}
        for condition, key in (("slowed", "slowed:skill effect"), ("quickened", "quickened:skill effect"),
                               ("front_mujoco", "front:effect"), ("every_mujoco", "every_mujoco:minus off")):
            for scale in "13":
                row, source = drawn[condition, scale], saved[f"{key}@{scale}x"]
                self.assertEqual([number(float(row[name])) for name in ("difference_pp", "low_pp", "high_pp")],
                                 [number(x) for x in (source["difference"], *source["ci95"])])
        # The learners beat the hand-written controller only where the paper says so.
        led = {(e, engine) for e in ("hospital", "forest", "ice", "disaster", "unknown_planet")
               for engine in ("fast", "mujoco")
               if rate(f"{e}_{engine}:reactive").mean() < rate(f"{e}_{engine}:primitive_3x_1u").mean()}
        self.assertEqual(led, {("disaster", "fast"), ("disaster", "mujoco"), ("hospital", "mujoco")})

    def test_given_repeats_on_new_learners(self):
        import csv
        import json

        import numpy as np

        saved = json.loads((ROOT / "results/repeat/contrasts.json").read_text(encoding="utf-8"))
        with (ROOT / "results/repeat/seeds.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([int(r["seed"]) for r in rows], list(range(1000, 1400)))
        rate = {name: np.array([100 * float(r[name]) for r in rows]) for name in rows[0] if name != "seed"}

        def span(pair):
            return " to ".join(number(x, True) for x in pair)

        settings = [(engine, key) for engine in ("fast", "mujoco") for key in ("1x_2u", "3x_1u")]
        for name, arm in (("Primitive only", "primitive"), ("Discovery", "reuse"), ("Given repeats", "given")):
            cells = " | ".join(f"{number(rate[f'{engine}:{arm}_{key}'].mean())}%" for engine, key in settings)
            self.quoted(f"| {name} | {cells} |")
        clear = "Given repeats are worth more than discovery"
        self.assertEqual([saved[f"given-reuse:{e}@{k[0]}x"]["reading"] for e, k in settings],
                         [clear] * 3 + ["No more than a small difference"])
        for contrast, engine, budgets in (("given-reuse", "fast", "13"), ("given-reuse", "mujoco", "13"),
                                          ("given-primitive", "fast", "13"), ("given-primitive", "mujoco", "3"),
                                          ("reuse-primitive", "mujoco", "13")):
            for budget in budgets:
                row = saved[f"{contrast}:{engine}@{budget}x"]
                self.quoted(number(abs(row["difference"])), span(row["adjusted"]))
        for engine, key in settings:
            self.assertTrue(saved[f"reuse-primitive:{engine}@{key[0]}x"]["reading"].endswith(". Repeated"))
        skills = [saved[f"skills@{budget}x"] for budget in "13"]
        first, second = (f"{100 * s['forward'] / s['accepted']:.0f}% of {s['accepted']}" for s in skills)
        self.quoted(f"{first} skills and {second}")
        # What is left of discovery's MuJoCo deficit without skills, in the new learners and in the first ones.
        shares = []
        with (ROOT / "results/diagnosis/seeds.csv").open(encoding="utf-8", newline="") as stream:
            old = list(csv.DictReader(stream))
        first_set = {n: np.array([100 * float(r[f"original_{n}"]) for r in old])
                     for n in (f"mujoco:{a}_{k}{x}" for k in ("1x_2u", "3x_1u")
                               for a, x in (("primitive", ""), ("reuse", ""), ("reuse", "_off")))}
        for source in (rate, first_set):
            for key in ("1x_2u", "3x_1u"):
                base = source[f"mujoco:primitive_{key}"].mean()
                shares.append(100 * (base - source[f"mujoco:reuse_{key}_off"].mean()) / (base - source[f"mujoco:reuse_{key}"].mean()))
        self.quoted("{:.0f}% and {:.0f}% of the deficit, compared with {:.0f}% and {:.0f}%".format(*shares))
        # The hand-written controller still led every learner in both simulators.
        for engine in ("fast", "mujoco"):
            best = max(rate[f"{engine}:{arm}_3x_1u"].mean() for arm in ("primitive", "reuse", "given"))
            self.quoted(f"{number(rate[f'{engine}:reactive'].mean())}% against {number(best)}%")

    def test_cost_of_searching(self):
        import csv
        import json

        import numpy as np

        saved = json.loads((ROOT / "results/gap/contrasts.json").read_text(encoding="utf-8"))

        def span(pair, signed=True):
            return " to ".join(number(x, signed) for x in pair)

        for key, name in (("A1", "Search, steps stored − primitive"),
                          ("A2", "Discovery, skills off − search, steps stored"),
                          ("A3", "Search, steps discarded − primitive"),
                          ("A4", "Search, steps stored − steps discarded"),
                          ("B1", "Fewer updates − primitive"),
                          ("B2", "Search, steps discarded − fewer updates")):
            row = saved[key]
            self.quoted(f"| {name} | {row['seeds']} | {number(row['difference'], True)} | {span(row['ci95'])} | {span(row['adjusted'])} |")
        # The planned rules left both sources unresolved because the second interval of each pair passed 2.5 points.
        self.assertEqual((saved["source"], saved["cost"]), ("Unresolved", "Unresolved"))
        self.assertTrue(all(saved[key]["adjusted"][1] >= 2.5 for key in ("A2", "A4")))
        self.quoted("so the formal reading is *unresolved*", "leaves the formal reading unresolved")
        with (ROOT / "results/gap/seeds.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([int(r["seed"]) for r in rows], list(range(600, 1400)))

        def gap(engine, left, right, *budgets):
            return np.mean([[100 * (float(r[f"{engine}:{left}_{b}"]) - float(r[f"{engine}:{right}_{b}"])) for r in rows]
                            for b in budgets]).item()

        both = ("1x_2u", "3x_1u")
        searched = [number(-gap(engine, "unused", "primitive", *both)) for engine in ("mujoco", "fast")]
        self.quoted("trailed by {} points in MuJoCo and by {} in the training simulator".format(*searched))
        extra = saved["A1:mujoco-fast"]
        self.quoted(f"was {number(-extra['difference'])} points (unadjusted 95% interval "
                    f"{span([-x for x in reversed(extra['ci95'])], False)})")
        for budget, phrase in zip(both, ("lost practice cost {} points and the stored steps returned {} (unadjusted 95% interval {})",
                                         "lost practice cost {} points and the stored steps cost another {} ({})")):
            stored = saved[f"A4:mujoco@{budget[0]}x:800"]
            low, high = sorted(abs(x) for x in stored["ci95"])
            self.quoted(phrase.format(number(-gap("mujoco", "discard", "primitive", budget)),
                                      number(abs(stored["difference"])), span((low, high), False)))
        self.quoted(f"lost practice cost {number(-gap('fast', 'discard', 'primitive', '1x_2u'))} points in the training simulator")
        with (ROOT / "results/gap/reverse.csv").open(encoding="utf-8", newline="") as stream:
            back = list(csv.DictReader(stream))
        self.assertEqual([int(r["seed"]) for r in back], list(range(1400, 1800)))
        self.assertTrue(all(r["fewer_updates"] == r["shadow_updates"] for r in back))
        full, fewer, search = (100 * np.mean([float(r[f"{n}_success"]) for r in back]) for n in ("primitive", "fewer", "shadow"))
        updates = [np.mean([float(r[f"{n}_updates"]) for r in back]) for n in ("fewer", "primitive")]
        self.quoted(f"fell from {number(full)}% to {number(fewer)}%", f"searched reached {number(search)}%",
                    f"{updates[0]:,.0f} on average instead of {updates[1]:,.0f}")
        low, high = saved["share"]["ci95"]
        self.quoted(f"reproduced {saved['share']['share']:.0%} of the loss from searching (unadjusted 95% interval {low:.0%} to {high:.0%})")

    @unittest.skipUnless(find_spec("scipy"), "The appendix statistics need SciPy")
    def test_appendix_tables_match_the_saved_results(self):
        from research.contrasts import fill, tables

        generated, sheet = tables()
        appendix = (ROOT / "research/appendix.md").read_text(encoding="utf-8")
        self.assertEqual(fill(appendix, generated), appendix)
        self.assertEqual((ROOT / "research/contrasts.csv").read_text(encoding="utf-8"), sheet)

    @unittest.skipUnless(find_spec("scipy"), "The appendix statistics need SciPy")
    def test_appendix_statistics_agree_with_known_answers(self):
        import numpy as np
        from research.contrasts import holm, sign_flip

        np.testing.assert_allclose(holm(np.array([.01, .04, .03])), [.03, .06, .06])
        # All eight pairs favour one side, so 2 of 256 sign patterns are as extreme.
        self.assertAlmostEqual(sign_flip(np.ones(8)), 2 / 256, delta=.002)
        self.assertEqual(sign_flip(np.array([1., -1.])), 1)


class PaperLayout(unittest.TestCase):
    def test_tables_and_figures_are_numbered_in_order_and_cited(self):
        import re
        from research.build_paper import document

        text = "\n\n".join((ROOT / "research" / name).read_text(encoding="utf-8") for name in ("paper.md", "appendix.md"))
        for kind, pattern, total in (("tab", r"^\*\*Table (\d+)\.\*\*", 29), ("fig", r"^!\[Figure (\d+)\.", 7)):
            self.assertEqual([int(n) for n in re.findall(pattern, text, re.M)], list(range(1, total + 1)))
            cited = set(re.findall(rf"\\ref\{{{kind}:(\d+)\}}", document()))
            self.assertEqual({int(n) for n in cited}, set(range(1, total + 1)))

    def test_every_section_is_numbered_and_every_reference_is_a_link(self):
        from research.build_paper import document

        text = document()
        self.assertNotRegex(text, r"section\*\{(?:\d|[A-Z]\.)")
        self.assertNotRegex(text, r"\b(?:Appendix|Appendices|Sections?|Tables?|Figures?) [A-Z\d]\b")


if __name__ == "__main__":
    unittest.main()
