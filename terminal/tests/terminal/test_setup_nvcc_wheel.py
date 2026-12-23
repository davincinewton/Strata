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


class ToolkitWheelRoute(unittest.TestCase):
    """No toolkit and no apt repo entry (Ubuntu 26.04 and every other distribution): the toolchain comes in as
    pip wheels in the venv - the user-local way, no sudo (12-17)."""

    def test_no_nvcc_and_no_apt_repo_installs_the_wheels(self):
        pip_calls, run_calls = [], []
        with mock.patch.object(setup, "find_nvcc", side_effect=[(None, None), ("/w/nvcc", (13, 0))]), \
             mock.patch.object(setup, "host_glibc_version", return_value=(2, 39)), \
             mock.patch.object(setup, "pip_install", side_effect=lambda pkgs, what: pip_calls.append(list(pkgs))), \
             mock.patch.object(setup, "ask", return_value="y"), \
             mock.patch.object(setup.shutil, "which", return_value="/usr/bin/g++"), \
             mock.patch.object(setup, "cuda_apt_repo", return_value=None), \
             mock.patch.object(setup, "run", side_effect=lambda cmd: run_calls.append(cmd)), \
             mock.patch.object(setup, "say"):
            nvcc, vcvars = setup.install_build_tools({"index": 0, "arch": 86}, True)
        self.assertEqual(nvcc, "/w/nvcc")                   # the wheel's nvcc, found by find_nvcc
        self.assertIsNone(vcvars)                           # Linux: no vcvars
        self.assertEqual(pip_calls, [setup.CUDA13_NVCC_WHEELS])
        self.assertEqual(run_calls, [])                       # no sudo, no package manager

    def test_a_glibc_2_42_host_upgrades_a_present_cuda_13_0(self):
        """Ubuntu 26.04's glibc 2.43: CUDA 13.0/13.1 declare rsqrt/rsqrtf without noexcept, which the
        newer glibc headers reject in compiler identification, so the wheel set is installed again,
        upgrading nvcc to 13.2.86 (whose _NV_RSQRT_SPECIFIER matches glibc >= 2.42)."""
        pip_calls, run_calls = [], []
        with mock.patch.object(setup, "find_nvcc", side_effect=[("/w/nvcc", (13, 0)), ("/w/nvcc", (13, 2))]), \
             mock.patch.object(setup, "host_glibc_version", return_value=(2, 43)), \
             mock.patch.object(setup, "pip_install", side_effect=lambda pkgs, what: pip_calls.append(list(pkgs))), \
             mock.patch.object(setup, "ask", return_value="y"), \
             mock.patch.object(setup.shutil, "which", return_value="/usr/bin/g++"), \
             mock.patch.object(setup, "cuda_apt_repo", return_value=None), \
             mock.patch.object(setup, "run", side_effect=lambda cmd, **kw: run_calls.append(cmd)), \
             mock.patch.object(setup, "say"):
            nvcc, _vcvars = setup.install_build_tools({"index": 0, "arch": 86}, True)
        self.assertEqual(pip_calls, [setup.CUDA13_NVCC_WHEELS])
        self.assertEqual(run_calls, [])                       # the wheel upgrade: no sudo

    def test_an_older_glibc_host_keeps_a_present_cuda_13_0(self):
        pip_calls = []
        with mock.patch.object(setup, "find_nvcc", return_value=("/w/nvcc", (13, 0))), \
             mock.patch.object(setup, "host_glibc_version", return_value=(2, 39)), \
             mock.patch.object(setup, "pip_install", side_effect=lambda pkgs, what: pip_calls.append(list(pkgs))), \
             mock.patch.object(setup.shutil, "which", return_value="/usr/bin/g++"), \
             mock.patch.object(setup, "say"):
            nvcc, _vcvars = setup.install_build_tools({"index": 0, "arch": 86}, True)
        self.assertEqual(nvcc, "/w/nvcc")
        self.assertEqual(pip_calls, [])                       # present and enough: nothing installed


if __name__ == "__main__":
    unittest.main()