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
        original = [float(r["p"]) for r in rows if r["study"] != "Retest"]
        later = float(fragile["p"]) * sum(p >= float(fragile["p"]) for p in original)
        self.assertEqual(len(original), 11)
        self.quoted(f"p = {later:.2f} over the eleven", f"p = {float(fragile['holm']):.2f} once the eight")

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


if __name__ == "__main__":
    unittest.main()
