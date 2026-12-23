"""Decisions that depend on what the Qwen4 engine declares (rel0230 pass: FAIL 1 - 4).

  * A SAVED run config uses its own route: a q4-lite config on a card where the default rule would say main still reads pictures with `--vision <file>` (FAIL 2), a main-route config keeps its bare `--vision`.
  * Before the q4_lite engine is on the disk the Control judges the engine it is about to install: strata_on_main (pictures, the draft layer, the route preview) from the feed entry it kept, the Intel Arc tier list
    from the SYCL package the feed offers this card (FAIL 3, FAIL 4); a card the feed has no tier package for lists none.
  * The install installs the engine FIRST, so the route is chosen with the real manifest (FAIL 1).
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import qwen4_kind as K  # noqa: E402
from strata_control import feed as feedmod  # noqa: E402
from strata_control import qwen4_family as F  # noqa: E402

_REAL_ROUTE_VRAM = F.route_vram_gib          # the conftest replaces it by "no card" for every test; the Intel tests want the real one
COMP = "C:/m/models/qwen4-35b-a3b"
VISION = COMP + "/Qwen4-35B-A3B-Vision.strata"
Q4L_CFG = {"exe": "component:strata-q4-lite/strata-q4-lite", "model_name": "qwen4-35b-a3b-compact", "backend": "cuda",
           "args": ["--model", COMP + "/Qwen4-35B-A3B-Compact.strata", "--ple-gguf", COMP + "/Qwen4-35B-A3B-PLE-Q4.gguf", "--max-ctx", "131072", "--vision", VISION],
           "vision": None}
MAIN_CFG = {"exe": "component:strata-q4-lite", "model_name": "qwen4-35b-a3b-compact", "backend": "cuda",
            "args": ["--pack", COMP + "/main/compact/pack", "--native", COMP + "/main/compact/Compact.gguf", "--native-dense-gguf", COMP + "/main/compact/Compact.gguf", "--kv-grow", "--vision"],
            "vision": {"exe": "component:strata-q4-lite/strata-vision", "mmproj": COMP + "/main/compact/vision/mmproj.gguf"}}


def declares(*words):
    return mock.patch("strata_control.shape_engine.installed", return_value=[SimpleNamespace(version="0.1.79", exe=Path("/eng/strata"), raw={"features": list(words)})])


class HostModelOptionsOnAFreshIntelPc(unittest.TestCase):
    """The app's Models page: the host asks the Control for the model table (strata_mcp.Strata.model_table, the same call the Terminal's catalog makes) and shows the family's sizes as "Model version". A fresh Intel B70 sandbox
    (the engine card installed the Strata engine only: no q4_lite component, no kept feed) listed only the UD and GSQ-RCO builds (rel0230 pass, intel-post-fresh-error.png)."""

    def table(self, hardware, vram=32.0):
        import tempfile
        sys.path.insert(0, str(TERMINAL / "tools"))
        import strata_mcp as M
        h = {"ram_gb": 64.0, "disk_free_gb": 5000.0, "os": "Windows", "cpu": {"avx2": True, "name": "x"},
             "gpus": [{"index": 0, "name": "Intel Arc Pro B70", "vendor": "intel", "vram_gb": vram, "usable": True, "arch": "bmg-g31"}]}
        with tempfile.TemporaryDirectory() as d, mock.patch("strata_control.shape_engine.installed", return_value=[]), mock.patch("strata_control.feed_models.cached_feed", return_value=None), \
                mock.patch("strata_control.shape_engine.planned_package", return_value=None), mock.patch("strata_control.updater.detect_hardware", return_value=hardware), \
                mock.patch.object(F, "sycl_tiers_platform", return_value=True):
            s = M.Strata(Path(d), TERMINAL)
            with mock.patch.object(s, "hardware", return_value=h), mock.patch.object(s, "disk_free", return_value=500.0):
                rows = [f for f in s.model_table(h) if f["family"] == F.FAMILY]
        return [size["model"] for f in rows for size in f["sizes"]]

    def test_the_b70_sees_compact_balanced_and_ultra_after_the_ud_builds_with_no_feed_and_no_engine(self):
        models = self.table({"platform": "windows-x86_64", "backend": "sycl", "runtime": "0.1.79", "intel_archs": ["bmg-g31"]})
        self.assertTrue(set(F.BUILDS) <= set(models), models)
        self.assertIn("UD-Q4_K_XL", models)                                                  # the UD builds stay (the recommendation); the picker orders them

    def test_an_older_arc_card_still_sees_no_tier(self):
        models = self.table({"platform": "windows-x86_64", "backend": "sycl", "runtime": "0.1.79", "intel_archs": ["dg2"]}, vram=12.0)
        self.assertFalse(set(F.BUILDS) & set(models), models)


class SavedConfigPictures(unittest.TestCase):
    def test_a_saved_config_says_whether_it_reads_pictures(self):
        """The update and the Load-time prepare ask the route rule with the config's own picture setting (Intel: pictures off may go to the main route)."""
        self.assertTrue(F.config_pictures(Q4L_CFG))
        self.assertFalse(F.config_pictures({**Q4L_CFG, "args": [a for a in Q4L_CFG["args"][:-2]]}))
        self.assertTrue(F.config_pictures({**MAIN_CFG}))


