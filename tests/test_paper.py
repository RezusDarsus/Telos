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


if __name__ == "__main__":
    unittest.main()
