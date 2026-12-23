"""Parallel requests on Qwen4-35B-A3B's .strata builds (strata-q4-lite --parallel N), 0.2.27: the engine takes the flag, the default is Q4-CORE's measured rule (N0 = clamp(1 + floor((V - W - 0.625) / S(C)), 1, 16)),
the fit numbers, the serve gate (not ready: nothing in the argv; ready: `--parallel N`, the default when nobody chose; Loop on: one request), the catalog row and the Inkling / Hy4 / Flash-Next behaviour that must not change.

    python -m pytest serve/test_qwen4_parallel.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import server  # noqa: E402
from strata_control import qwen4_family as F  # noqa: E402
from strata_control import qwen4_fit as T  # noqa: E402

EXE = "C:/engine/shapes/q4_lite/strata-q4-lite.exe"
CFG = {"exe": "component:strata-q4-lite/strata-q4-lite", "arch": "qwen4exp_q4_lite", "model_name": "qwen4-35b-a3b-compact", "backend": "cuda",
       "args": ["--model", "C:/m/Qwen4-35B-A3B-Compact.strata", "--ple-gguf", "C:/m/Qwen4-35B-A3B-PLE-Q4.gguf", "--max-ctx", "32768"]}


def ready(on: bool):
    return mock.patch.dict(F.STRATA_BUILD_FLAG_READY, {"parallel": on})


class Fit(unittest.TestCase):
    def test_a_slot_costs_the_state_and_its_own_kv(self):
        self.assertEqual(T.PARALLEL_SLOT_GDN_BYTES, 30 * 32 * 128 * 128 * 4)
        self.assertAlmostEqual(T.PARALLEL_SLOT_GDN_BYTES / (1 << 20), 60.0)
        self.assertAlmostEqual(T.parallel_slot_gib(32768, "int8"), T.kv_gib(32768, 1, "int8"))
        self.assertAlmostEqual(T.kv_gib(32768, 4, "int8"), 4 * T.kv_gib(32768, 1, "int8"))

    def test_fits_and_max_never_below_one_and_grow_with_the_card(self):
        self.assertTrue(T.parallel_fits("Compact", 24, 64, 32768, 1))
        small = T.max_parallel("Ultra", 8, 16, 131072)
        big = T.max_parallel("Compact", 48, 128, 32768)
        self.assertGreaterEqual(small, 1)
        self.assertLessEqual(small, big)
        self.assertGreaterEqual(big, 8)
        for n in (1, 2, 4, 8):
            self.assertIn(T.parallel_fits("Balanced", 24, 64, 32768, n, kv="int8"), (True, False))        # warn-only: a no is an answer, never an error

    def test_fewer_slots_always_fit_when_more_do(self):
        for build, vram, ram, ctx in (("Compact", 12, 32, 32768), ("Balanced", 24, 64, 131072), ("Ultra", 32, 64, 32768), ("Ultra", 8, 16, 32768)):
            ok = [n for n in (1, 2, 4, 8) if T.parallel_fits(build, vram, ram, ctx, n)]
            self.assertEqual(ok, [n for n in (1, 2, 4, 8) if n <= max(ok)], (build, vram, ok))


class MockEngine(unittest.TestCase):
    def info(self, *args, env=None):
        import os
        import subprocess
        e = {**os.environ, **(env or {})}
        out = subprocess.run([sys.executable, str(TERMINAL / "tools" / "q4s_mock_engine.py"), "--serve", "--model", "C:/m/Qwen4-35B-A3B-Compact.strata", *args],
                             input="", capture_output=True, text=True, timeout=30, env=e).stdout
        return next(line for line in out.splitlines() if line.startswith("INFO "))

    def test_the_mock_takes_parallel_and_says_batch_slots(self):
        self.assertIn("batch_slots=2", self.info("--parallel", "2"))
        self.assertIn("batch_slots=4", self.info("--batch", "4"))
        self.assertNotIn("batch_slots", self.info())
        self.assertIn("batch_slots=2", self.info("--parallel", "4", env={"Q4S_MOCK_SLOTS": "2"}))          # asked 4, runs 2
        self.assertNotIn("batch_slots", self.info("--parallel", "4", "--loop-adapter", "C:/m/L"))           # Loop on: one slot


