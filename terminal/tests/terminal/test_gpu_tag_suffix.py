"""Multi-GPU installs name their run config and start script with the GPUs' combination
(setup.py run_tag + a._gpu_tag_suffix, set in main() when more than one card is chosen),
and the lookups that read those names back must still find them."""
from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import setup  # noqa: E402


def fam():
    return {"tag": "qwen4-35b-a3b-", "name": "qwen4-35b-a3b"}


class RunTagGpuSuffix(unittest.TestCase):
    def test_no_suffix_without_a_multi_gpu_choice(self):
        a = types.SimpleNamespace(custom_label=None, gguf_dir=None)
        self.assertEqual(setup.run_tag(a, "qwen4", fam(), "UD-Q5_K_XL"), "qwen4-35b-a3b-UD-Q5_K_XL")

    def test_the_combination_is_appended_when_set(self):
        a = types.SimpleNamespace(custom_label=None, gguf_dir=None, _gpu_tag_suffix="-gpu0-1")
        self.assertEqual(setup.run_tag(a, "qwen4", fam(), "UD-Q5_K_XL"), "qwen4-35b-a3b-UD-Q5_K_XL-gpu0-1")

    def test_the_suffix_is_sorted_and_keeps_every_card(self):
        a = types.SimpleNamespace(custom_label=None, gguf_dir=None,
                                  _gpu_tag_suffix="-gpu" + "-".join(str(i) for i in sorted([2, 0, 1])))
        self.assertEqual(setup.run_tag(a, "qwen4", fam(), "Compact"), "qwen4-35b-a3b-Compact-gpu0-1-2")


class ChoicesFromConfigStripsGpuSuffix(unittest.TestCase):
    def write(self, name, cfg):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / name
        path.write_text(json.dumps(cfg), encoding="utf-8")
        return setup.choices_from_config(path)

    def test_a_multi_gpu_config_reads_back_its_family_and_size(self):
        ch = self.write("strata-qwen4-35b-a3b-ud-q5_k_xl-gpu0-1.json",
                        {"args": ["--max-context", "1048576"], "arch": "qwen4exp_q4_lite"})
        self.assertEqual(ch["family"], "qwen4-35b-a3b")
        self.assertEqual(ch["model"], "UD-Q5_K_XL")
        self.assertEqual(ch["context"], 1048576)

    def test_a_plain_config_reads_back_the_same(self):
        ch = self.write("strata-qwen4-35b-a3b-ud-q5_k_xl.json",
                        {"args": ["--max-context", "1048576"], "arch": "qwen4exp_q4_lite"})
        self.assertEqual(ch["model"], "UD-Q5_K_XL")


class InstalledConfigFindsGpuSuffix(unittest.TestCase):
    """Catalog.installed_config(tag) must find a -gpu... install, preferring the plain name."""

    def _stub(self, root):
        class _Stub:
            pass
        s = _Stub()
        s.root = root
        s.places = []
        return s

    def test_a_multi_gpu_config_is_found_by_the_base_tag(self):
        from strata_cli.launch.catalog import Catalog
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "strata-q4-gpu0-1.json").write_text("{}", encoding="utf-8")
            p = Catalog.installed_config(self._stub(Path(d)), "q4")
            self.assertIsNotNone(p)
            self.assertEqual(p.name, "strata-q4-gpu0-1.json")

    def test_the_plain_name_wins_over_a_multi_gpu_one(self):
        from strata_cli.launch.catalog import Catalog
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "strata-q4-gpu0-1.json").write_text("{}", encoding="utf-8")
            (Path(d) / "strata-q4.json").write_text("{}", encoding="utf-8")
            self.assertEqual(Catalog.installed_config(self._stub(Path(d)), "q4").name, "strata-q4.json")

    def test_a_multi_gpu_poly_config_is_the_fallback(self):
        from strata_cli.launch.catalog import Catalog
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "strata-q4-gpu0-1-poly.json").write_text("{}", encoding="utf-8")
            self.assertEqual(Catalog.installed_config(self._stub(Path(d)), "q4").name, "strata-q4-gpu0-1-poly.json")

    def test_a_missing_multi_gpu_config_is_still_none(self):
        from strata_cli.launch.catalog import Catalog
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(Catalog.installed_config(self._stub(Path(d)), "q4"))


if __name__ == "__main__":
    unittest.main()
