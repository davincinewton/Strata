"""The opt-in routed-expert override (#9554) reaches the run config from setup's command line or its question.

What these tests pin:
  * --moe-top-k's value is a whole number in the engine's 1..16 range, checked at the command line;
  * explicit_args names --moe-top-k and --moe-topk-norm-calibration when the run sets them, and nothing when it does not
    (the default path is unchanged);
  * a first install writes them into the config's args and user_args; a setup run again keeps them, a new value replaces
    the earlier one, and an explicit "none" turns a kept calibration off;
  * moe_override_choice: a word on the command line wins, --yes takes the default (12, token_alpha), otherwise the
    run is asked - the width (1-16, default 12) and the calibration (token_alpha, default) - and the answers are
    what setup writes; an explicit "no" turns it off.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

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

    def test_the_question_answer_reaches_the_run_config(self):
        a = types.SimpleNamespace(vram_reserve_mib=None, moe_top_k=None, moe_topk_norm_calibration=None, yes=False)
        with mock.patch.object(setup, "ask", side_effect=["y", "16", "token_alpha"]), \
             mock.patch.object(setup, "say"):
            a.moe_top_k, a.moe_topk_norm_calibration = setup.moe_override_choice(a)   # what install_qwen4 does
        out = self.write(setup.explicit_args(a))
        self.assertEqual(self.value(out, "--moe-top-k"), "16")
        self.assertEqual(self.value(out, "--moe-topk-norm-calibration"), "token_alpha")


class MoeOverrideChoice(unittest.TestCase):
    def test_a_word_on_the_command_line_wins_and_nothing_is_asked(self):
        a = types.SimpleNamespace(moe_top_k=8, moe_topk_norm_calibration="none", yes=False)
        with mock.patch.object(setup, "ask", side_effect=AssertionError("must not ask")) as amock, \
             mock.patch.object(setup, "say"):
            self.assertEqual(setup.moe_override_choice(a), (8, "none"))
        amock.assert_not_called()

    def test_yes_takes_the_default_and_asks_nothing(self):
        a = types.SimpleNamespace(moe_top_k=None, moe_topk_norm_calibration=None, yes=True)
        with mock.patch.object(setup, "ask", side_effect=AssertionError("must not ask")), \
             mock.patch.object(setup, "say"):
            self.assertEqual(setup.moe_override_choice(a), (setup.MOE_TOP_K_DEFAULT, setup.MOE_NORM_CAL_DEFAULT))
            self.assertEqual((setup.MOE_TOP_K_DEFAULT, setup.MOE_NORM_CAL_DEFAULT), (12, "token_alpha"))

    def test_saying_no_writes_nothing(self):
        a = types.SimpleNamespace(moe_top_k=None, moe_topk_norm_calibration=None, yes=False)
        with mock.patch.object(setup, "ask", return_value="n") as amock, \
             mock.patch.object(setup, "say"):
            self.assertEqual(setup.moe_override_choice(a), (None, None))
        self.assertEqual(amock.call_count, 1)                     # the opt-in question only, no width or calibration

    def test_opting_in_asks_the_width_and_the_calibration(self):
        a = types.SimpleNamespace(moe_top_k=None, moe_topk_norm_calibration=None, yes=False)
        with mock.patch.object(setup, "ask", side_effect=["y", "8", "none"]) as amock, \
             mock.patch.object(setup, "say"):
            self.assertEqual(setup.moe_override_choice(a), (8, "none"))
        self.assertEqual(amock.call_args_list[0].args[0], "Use the routed-expert override?")
        self.assertEqual(amock.call_count, 3)

    def test_the_defaults_are_12_and_token_alpha(self):
        a = types.SimpleNamespace(moe_top_k=None, moe_topk_norm_calibration=None, yes=False)
        with mock.patch.object(setup, "ask", side_effect=["y", "12", "token_alpha"]) as amock, \
             mock.patch.object(setup, "say"):
            self.assertEqual(setup.moe_override_choice(a), (12, "token_alpha"))
        self.assertEqual(amock.call_args_list[0].args[2], "y")             # Enter on the question: on
        self.assertEqual(amock.call_args_list[1].args[2], "12")            # Enter on the width: 12
        self.assertEqual(amock.call_args_list[2].args[2], "token_alpha")   # Enter on the calibration: token_alpha


class MtpAfterOverride(unittest.TestCase):
    def test_answering_no_turns_mtp_off_and_drops_its_keys(self):
        a = types.SimpleNamespace(moe_top_k=16, mtp=None, yes=False)
        with mock.patch.object(setup, "qwen4_trained_top_k", return_value=8), \
             mock.patch.object(setup, "ask", return_value="n") as amock, \
             mock.patch.object(setup, "say"):
            self.assertEqual(setup.qwen4_mtp_after_override(a, "auto"), "off")
        self.assertEqual(amock.call_args_list[0].args[0], "Run the MTP draft layer with the override?")
        self.assertEqual(a.mtp, "off")        # qwen4_off_cleaner takes the config's MTP keys with an --mtp off

    def test_answering_yes_keeps_mtp_at_the_override_width(self):
        a = types.SimpleNamespace(moe_top_k=12, mtp=None, yes=False)
        with mock.patch.object(setup, "qwen4_trained_top_k", return_value=8), \
             mock.patch.object(setup, "ask", return_value="y") as amock, \
             mock.patch.object(setup, "say"):
            self.assertEqual(setup.qwen4_mtp_after_override(a, "auto"), "auto")
        self.assertEqual(amock.call_count, 1)
        self.assertIsNone(a.mtp)

    def test_the_trained_width_keeps_mtp_on_and_asks_nothing(self):
        a = types.SimpleNamespace(moe_top_k=8, mtp=None)
        with mock.patch.object(setup, "qwen4_trained_top_k", return_value=8), \
             mock.patch.object(setup, "ask", side_effect=AssertionError("must not ask")) as amock:
            self.assertEqual(setup.qwen4_mtp_after_override(a, "auto"), "auto")   # the override is a no-op at 8
        amock.assert_not_called()
        self.assertIsNone(a.mtp)

    def test_a_width_the_geometry_does_not_declare_keeps_mtp_off(self):
        a = types.SimpleNamespace(moe_top_k=8, mtp=None)
        with mock.patch.object(setup, "qwen4_trained_top_k", return_value=None), \
             mock.patch.object(setup, "ask", side_effect=AssertionError("must not ask")) as amock:
            self.assertEqual(setup.qwen4_mtp_after_override(a, "auto"), "off")    # the safe pairing
        amock.assert_not_called()
        self.assertEqual(a.mtp, "off")

    def test_without_the_override_mtp_is_untouched(self):
        a = types.SimpleNamespace(moe_top_k=None, mtp=None)
        self.assertEqual(setup.qwen4_mtp_after_override(a, "auto"), "auto")
        self.assertIsNone(a.mtp)

    def test_an_explicit_mtp_off_stays_off(self):
        a = types.SimpleNamespace(moe_top_k=16, mtp="off")
        self.assertEqual(setup.qwen4_mtp_after_override(a, "off"), "off")


class ChoicesFromConfigMoe(unittest.TestCase):
    """An adopted copy (setup with no flags in a new folder) is set up like the earlier install: the
    routed-expert override of its config is carried, or a --yes adoption would silently lose it."""

    def choices(self, args):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "strata-qwen4-35b-a3b-ud-q4_k_xl.json"
        path.write_text(json.dumps({"args": args, "arch": "qwen4exp_q4_lite"}), encoding="utf-8")
        return setup.choices_from_config(path)

    def test_the_override_is_read_back_from_the_config(self):
        ch = self.choices(["--model", "x", "--moe-top-k", "16", "--moe-topk-norm-calibration", "token_alpha"])
        self.assertEqual(ch["moe_top_k"], 16)
        self.assertEqual(ch["moe_topk_norm_calibration"], "token_alpha")

    def test_no_override_reads_as_none(self):
        ch = self.choices(["--model", "x"])
        self.assertIsNone(ch["moe_top_k"])
        self.assertIsNone(ch["moe_topk_norm_calibration"])


class TrainedTopK(unittest.TestCase):
    def test_the_geometry_header_says_the_trained_width(self):
        self.assertEqual(setup.qwen4_trained_top_k("q4_lite"), 8)    # include/strata/core/geometries/q4_lite.hpp

    def test_a_shape_without_a_header_says_nothing(self):
        self.assertIsNone(setup.qwen4_trained_top_k("no_such_shape"))


if __name__ == "__main__":
    unittest.main()
