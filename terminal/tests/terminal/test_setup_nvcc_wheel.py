"""find_nvcc finds the CUDA toolkit where the repo's own pip mechanism puts it: the nvidia wheels' nvcc in the
running interpreter's site-packages, beside the runtime libraries cuda_lib_dirs already reads (12-17: a PC whose
only toolkit is the wheel was asked to install one from NVIDIA)."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import setup  # noqa: E402


class NvccWheel(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.sp = Path(self._tmp.name) / "site-packages"

    def wheel(self, cu, ver):
        d = self.sp / "nvidia" / cu / "bin"
        d.mkdir(parents=True)
        exe = d / "nvcc"
        exe.write_text(f"#!/bin/sh\necho 'Cuda compilation tools, release {ver}, V{ver}.0'\n", encoding="utf-8")
        exe.chmod(exe.stat().st_mode | 0o755)
        return str(exe)

    def test_the_wheel_nvcc_is_found(self):
        path = self.wheel("cu13", "13.5")
        with mock.patch.object(sys, "path", [str(self.sp)]):
            self.assertEqual(setup.find_nvcc(), (path, (13, 5)))

    def test_the_newest_wheel_wins(self):
        self.wheel("cu12", "12.9")
        new = self.wheel("cu13", "13.5")
        with mock.patch.object(sys, "path", [str(self.sp)]):
            self.assertEqual(setup.find_nvcc(), (new, (13, 5)))

    def test_below_refuses_a_wheel_it_must_not_use(self):
        self.wheel("cu13", "13.5")
        with mock.patch.object(sys, "path", [str(self.sp)]):
            self.assertEqual(setup.find_nvcc(below=(13, 0)), (None, None))

    def test_the_wheel_root_gets_the_unversioned_sonames_cmake_looks_for(self):
        """Pip wheels ship libcudart.so.13 only; CMake's FindCUDAToolkit wants libcudart.so (12-17)."""
        nvcc = self.wheel("cu13", "13.5")
        lib = self.sp / "nvidia" / "cu13" / "lib"
        lib.mkdir(parents=True)
        (lib / "libcudart.so.13").write_bytes(b"")
        defs = setup.toolkit_root_defs(nvcc)
        self.assertEqual(defs, [f"-DCUDAToolkit_ROOT={self.sp / 'nvidia' / 'cu13'}"])
        self.assertTrue((lib / "libcudart.so").is_symlink())
        setup.toolkit_root_defs(nvcc)                       # once: the second call changes nothing
        self.assertEqual([p.name for p in lib.iterdir()], ["libcudart.so", "libcudart.so.13"])


if __name__ == "__main__":
    unittest.main()