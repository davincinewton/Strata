"""M3: which engine runs Qwen4-35B-A3B — the choice rule, the config predicate, the managed start's
entry point, and the tuning skip.  The rule is the owner's: an NVIDIA card under QWEN4_POLY_MIN_VRAM_GB
goes to poly (it fits 1M + MTP where Strata's prefill staging does not); AMD stays on Strata (poly has no
AMD vision) with the context capped on a small card; everything else is asked (Strata default).  The
predicate and the entry point decide, per run config, whether a start goes through serve/server-poly.py
(strata-poly takes the config's args verbatim; server.py would append flags it refuses)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strata_control import qwen4_family as F
from strata_control import runtime


class EngineChoiceRule(unittest.TestCase):
    def test_nvidia_under_the_threshold_goes_to_poly_without_asking(self):
        for vram in (4.0, 8.0, 9.9):
            engine, cap, decided = F.qwen4_engine_choice(vram, False, env={})
            self.assertEqual(engine, "poly", vram)
            self.assertTrue(decided, vram)
            self.assertIsNone(cap, vram)

    def test_nvidia_at_or_over_the_threshold_is_asked(self):
        for vram in (10.0, 11.9, 12.0, 16.0, 24.0):
            engine, cap, decided = F.qwen4_engine_choice(vram, False, env={})
            self.assertIsNone(engine, vram)
            self.assertFalse(decided, vram)

    def test_amd_stays_on_strata_and_a_small_card_caps_the_context(self):
        self.assertEqual(F.qwen4_engine_choice(8.0, True, env={}), ("strata", F.QWEN4_AMD_SMALL_CTX, True))
        # the AMD cap is its own number (12), above the poly floor (10): an 11 GB AMD card still caps
        self.assertEqual(F.qwen4_engine_choice(11.9, True, env={}), ("strata", F.QWEN4_AMD_SMALL_CTX, True))
        self.assertEqual(F.qwen4_engine_choice(12.0, True, env={}), ("strata", None, True))
        self.assertEqual(F.qwen4_engine_choice(24.0, True, env={}), ("strata", None, True))

    def test_the_environment_overrides_the_card(self):
        self.assertEqual(F.qwen4_engine_choice(24.0, False, env={F.QWEN4_ENGINE_ENV: "poly"}), ("poly", None, True))
        self.assertEqual(F.qwen4_engine_choice(8.0, False, env={F.QWEN4_ENGINE_ENV: "strata"}), ("strata", None, True))
        # an AMD card forced to Strata under the threshold still caps the context
        self.assertEqual(F.qwen4_engine_choice(8.0, True, env={F.QWEN4_ENGINE_ENV: "strata"}),
                         ("strata", F.QWEN4_AMD_SMALL_CTX, True))

    def test_an_unknown_environment_word_is_ignored(self):
        self.assertEqual(F.qwen4_engine_choice(8.0, False, env={F.QWEN4_ENGINE_ENV: "nonsense"}), ("poly", None, True))


class EngineChoiceCallSite(unittest.TestCase):
    """install_qwen4 must pass the selected backend (`hip`), not the raw `amd` card list: on a dual-vendor
    PC that picks NVIDIA, a truthy card list forced Strata and bypassed the <10 GB poly rule and the ask."""

    def test_install_qwen4_passes_hip_not_the_amd_list(self):
        text = (ROOT / "setup.py").read_text(encoding="utf-8")
        self.assertIn("qwen4_family.qwen4_engine_choice(vram_gib, hip, env=os.environ)", text)
        self.assertNotIn("qwen4_family.qwen4_engine_choice(vram_gib, amd,", text)


class PolyConfigPredicate(unittest.TestCase):
    def test_the_run_config_key_decides(self):
        self.assertTrue(F.is_poly_config({"qwen4_engine": "poly"}))
        self.assertTrue(F.is_poly_config({"qwen4_engine": "POLY"}))
        self.assertFalse(F.is_poly_config({"qwen4_engine": "strata"}))

    def test_the_engine_reference_is_the_fallback(self):
        self.assertTrue(F.is_poly_config({"exe": "component:strata-poly"}))
        self.assertTrue(F.is_poly_config({"exe": "strata-poly"}))
        # a Strata GGUF config shares the arch but not the engine: it is not poly
        self.assertFalse(F.is_poly_config({"arch": "qwen4exp_q4_lite", "exe": "component:strata-q4-lite"}))
        self.assertFalse(F.is_poly_config({"exe": "component:strata-q4-lite"}))

    def test_a_bad_config_is_never_poly(self):
        for bad in (None, "x", 42, {}, {"qwen4_engine": None}, {"exe": None}):
            self.assertFalse(F.is_poly_config(bad), bad)

    def test_the_file_variant_reads_a_config_and_never_raises(self):
        with tempfile.TemporaryDirectory() as d:
            poly = Path(d) / "poly.json"
            poly.write_text(json.dumps({"qwen4_engine": "poly"}), encoding="utf-8")
            self.assertTrue(F.is_poly_config_file(poly))
            strata = Path(d) / "strata.json"
            strata.write_text(json.dumps({"exe": "component:strata-q4-lite"}), encoding="utf-8")
            self.assertFalse(F.is_poly_config_file(strata))
            broken = Path(d) / "broken.json"
            broken.write_text("{not json", encoding="utf-8")
            self.assertFalse(F.is_poly_config_file(broken))
            self.assertFalse(F.is_poly_config_file(Path(d) / "missing.json"))


class ManagedStartEntryPoint(unittest.TestCase):
    def test_a_poly_config_starts_through_server_poly(self):
        entry = runtime.server_entry_for(json.dumps({"qwen4_engine": "poly"}).encode("utf-8"))
        self.assertEqual(entry, [str(ROOT / "serve" / "server-poly.py")])

    def test_everything_else_keeps_the_stock_start(self):
        for cfg in ({"exe": "component:strata-q4-lite"}, {"exe": "component:strata-engine"}, {}):
            self.assertEqual(runtime.server_entry_for(json.dumps(cfg).encode("utf-8")), ["-m", "serve.server"], cfg)

    def test_an_unreadable_config_keeps_the_stock_start(self):
        self.assertEqual(runtime.server_entry_for(b"{not json"), ["-m", "serve.server"])


class InstalledConfigFindsPoly(unittest.TestCase):
    """The launch flow finds an install by its tag (strata-<tag>.json).  A poly install names its config with
    the "-poly" suffix, so installed_config must find it too — and the stock name wins when both exist."""

    def _stub(self, root):
        class _Stub:
            pass
        s = _Stub()
        s.root = root
        s.places = []
        return s

    def test_a_poly_config_is_found_by_the_base_tag(self):
        from strata_cli.launch.catalog import Catalog
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "strata-qwen4-35b-a3b-ud-q5_k_xl-poly.json").write_text("{}", encoding="utf-8")
            p = Catalog.installed_config(self._stub(Path(d)), "qwen4-35b-a3b-ud-q5_k_xl")
            self.assertIsNotNone(p)
            self.assertEqual(p.name, "strata-qwen4-35b-a3b-ud-q5_k_xl-poly.json")

    def test_the_stock_config_wins_when_both_exist(self):
        from strata_cli.launch.catalog import Catalog
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "strata-q4.json").write_text("{}", encoding="utf-8")
            (Path(d) / "strata-q4-poly.json").write_text("{}", encoding="utf-8")
            p = Catalog.installed_config(self._stub(Path(d)), "q4")
            self.assertEqual(p.name, "strata-q4.json")

    def test_a_missing_config_is_still_none(self):
        from strata_cli.launch.catalog import Catalog
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(Catalog.installed_config(self._stub(Path(d)), "q4"))


class PolyTagSuffix(unittest.TestCase):
    def test_the_suffix_is_poly(self):
        self.assertEqual(F.QWEN4_POLY_TAG_SUFFIX, "-poly")


class TuningSkipsPoly(unittest.TestCase):
    def _runner(self):
        from strata_cli.launch import runner as R
        from strata_cli.launch import settings as S
        s = S.LaunchSettings(family="qwen4-35b-a3b", model="UD-Q5_K_XL", context=131072, tune="quick")
        lines = []
        r = R.Runner(s, emit=lambda ev, *a, **k: lines.append(ev.text))
        return r, lines

    def test_a_poly_config_is_not_tuned_and_says_why(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = Path(d) / "poly.json"
            cfg.write_text(json.dumps({"qwen4_engine": "poly", "exe": "component:strata-poly"}), encoding="utf-8")
            r, lines = self._runner()
            r.config_path = cfg
            self.assertFalse(r.tuning_applies())
            r.tune()
            self.assertEqual(lines, ["Tuning skipped: the poly engine runs with its own settings."])

    def test_a_strata_config_is_still_tuned(self):
        r, _ = self._runner()
        r.config_path = None                       # no config yet: the stock answer stands
        self.assertTrue(r.tuning_applies())


class SavedEngineChoiceGone(unittest.TestCase):
    """No engine choice is remembered between runs (owner, 2026-12-17): the ask case asks every time, and the
    saved-choice helper is gone - a previous config's "qwen4_engine" names the entry point, not the choice."""

    def test_the_helper_is_gone(self):
        import setup as strata_setup
        self.assertFalse(hasattr(strata_setup, "qwen4_saved_engine"))


if __name__ == "__main__":
    unittest.main()