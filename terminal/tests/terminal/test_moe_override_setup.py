"""The opt-in routed-expert override (#9554) reaches the run config from setup's command line.

What these tests pin:
  * --moe-top-k's value is a whole number in the engine's 1..16 range, checked at the command line;
  * explicit_args names --moe-top-k and --moe-topk-norm-calibration when the run sets them, and nothing when it does not
    (the default path is unchanged);
  * a first install writes them into the config's args and user_args; a setup run again keeps them, a new value replaces
    the earlier one, and an explicit "none" turns a kept calibration off.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import setup  # noqa: E402


def run(moe_top_k=None, cal=None):
    """A parsed command line: the override's two options set, everything explicit_args reads else None."""
    return types.SimpleNamespace(vram_reserve_mib=None, moe_top_k=moe_top_k, moe_topk_norm_calibration=cal)


class MoeTopKValue(unittest.TestCase):
    def test_a_whole_number_in_the_range_passes(self):
        self.assertEqual(setup.moe_top_k_value("1"), 1)
        self.assertEqual(setup.moe_top_k_value("8"), 8)
        self.assertEqual(setup.moe_top_k_value("16"), 16)

    def test_outside_the_range_or_not_a_whole_number_is_refused(self):
        for bad in ("0", "17", "-1", "x", "4.5", ""):
            with self.assertRaises(argparse.ArgumentTypeError):
                setup.moe_top_k_value(bad)


class ExplicitArgs(unittest.TestCase):
    def test_nothing_is_named_when_the_run_sets_nothing(self):
        self.assertEqual(setup.explicit_args(run()), [])

    def test_the_override_is_named_when_set(self):
        self.assertEqual(setup.explicit_args(run(16, "token_alpha")),
                         ["--moe-top-k", "16", "--moe-topk-norm-calibration", "token_alpha"])

    def test_a_width_alone_and_a_calibration_alone_are_named(self):
        self.assertEqual(setup.explicit_args(run(4, None)), ["--moe-top-k", "4"])
        self.assertEqual(setup.explicit_args(run(None, "none")), ["--moe-topk-norm-calibration", "none"])


class ConfigWrite(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "strata-qwen4.json"

    def write(self, explicit):
        """write_setup_config over a generated config, as a setup run does; returns what was written."""
        cfg = {"exe": "strata", "args": ["--pack", "p", "--spec", "2"], "model_name": "qwen4"}
        setup.write_setup_config(self.path, cfg, None, explicit)
        return json.loads(self.path.read_text(encoding="utf-8"))

    @staticmethod
    def value(out, flag):
        return out["args"][out["args"].index(flag) + 1]

    def test_a_first_install_writes_the_override_into_the_config(self):
        out = self.write(setup.explicit_args(run(16, "token_alpha")))
        self.assertEqual(self.value(out, "--moe-top-k"), "16")
        self.assertEqual(self.value(out, "--moe-topk-norm-calibration"), "token_alpha")
        self.assertIn("--moe-top-k", out["user_args"])          # kept from the next run on

    def test_nothing_is_written_when_the_run_sets_nothing(self):
        out = self.write(setup.explicit_args(run()))
        self.assertNotIn("--moe-top-k", out["args"])
        self.assertNotIn("--moe-topk-norm-calibration", out["args"])
        self.assertNotIn("user_args", out)

    def test_a_rerun_without_the_flags_keeps_them(self):
        self.write(setup.explicit_args(run(16, "token_alpha")))
        out = self.write(setup.explicit_args(run()))
        self.assertEqual(self.value(out, "--moe-top-k"), "16")
        self.assertEqual(self.value(out, "--moe-topk-norm-calibration"), "token_alpha")

    def test_a_new_value_replaces_the_earlier_one(self):
        self.write(setup.explicit_args(run(16, "token_alpha")))
        out = self.write(setup.explicit_args(run(8, "token_alpha")))
        self.assertEqual(self.value(out, "--moe-top-k"), "8")
        self.assertEqual(out["user_args"][out["user_args"].index("--moe-top-k") + 1], "8")

    def test_an_explicit_none_turns_a_kept_calibration_off(self):
        self.write(setup.explicit_args(run(16, "token_alpha")))
        out = self.write(setup.explicit_args(run(None, "none")))
        self.assertEqual(self.value(out, "--moe-topk-norm-calibration"), "none")


if __name__ == "__main__":
    unittest.main()
