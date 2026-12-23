"""Qwen4-35B-A3B's engine is compiled from this source in a checkout, never fetched.

What these tests pin:
  * a source checkout compiles the q4_lite shape locally with or without `--build`, even when the component folder
    holds one (a component of another version says nothing about this source tree), and nothing is fetched;
  * a build that cannot run here stops setup, unless STRATA_ALLOW_NO_ENGINE=1 keeps the model-only install;
  * a Mac (the q4_lite build has no Metal branch) keeps the component path;
  * build_shape_engine configures CMake with -DSTRATA_GEOMETRY=q4_lite and the CUDA backend, builds the `strata`
    target, and installs the binary + BUILD.json into engine-q4_lite/;
  * on an AMD card (hip=True) the HIP toolchain is configured as build_engine_hip configures it: rocm_root (the
    system's ROCm, else AMD's TheRock wheels), the compiler and library folders, and the build environment;
  * the CPU image reader (strata-vision, tools/vision without CUDA) is built beside it and recorded in BUILD.json -
    pictures are on by default for Qwen4 and the reader is the CPU one - and kept while the reader's source is
    unchanged (a second run does not recompile it); a run whose pictures decision is off (--vision no, or the
    question's n) compiles no reader;
  * a shape without a local build (the default Flash-Next geometry) is not compiled by it.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

EXE = "strata.exe" if os.name == "nt" else "strata"
VEXE = "strata-vision.exe" if os.name == "nt" else "strata-vision"


class ShapeEngineStepBuildsQ4Lite(unittest.TestCase):
    def test_with_build_the_q4_lite_engine_is_compiled_not_fetched(self):
        import setup as strata_setup

        with tempfile.TemporaryDirectory() as td:
            eng_dir = Path(td) / "engine-q4_lite"
            eng_dir.mkdir(parents=True)
            (eng_dir / EXE).write_bytes(b"ELF")
            (eng_dir / "BUILD.json").write_text(
                json.dumps({"version": "local", "backend": "cuda", "source": "local", "shape": "q4_lite", "entrypoint": EXE}),
                encoding="utf-8")
            strata_setup.SHAPE_ENGINE.clear()
            strata_setup.SHAPE_ENGINE["shape"] = "q4_lite"
            a = SimpleNamespace(build=True, yes=True)
            with mock.patch.object(strata_setup, "CONTROL", False), \
                 mock.patch.object(strata_setup, "build_shape_engine", return_value=eng_dir) as bmock, \
                 mock.patch.object(strata_setup, "cuda_lib_dirs", return_value=[]):
                _llama, eng, meta, _libs, _gpu, _vis = strata_setup.shape_engine_step(a, {"index": 0}, "none", hip=False)
                self.assertTrue(bmock.called)
                self.assertEqual(bmock.call_args[0][0], "q4_lite")                  # the shape, compiled here
                self.assertTrue(bmock.call_args.kwargs["images"])                   # no pictures decision recorded: the default (on)
                self.assertEqual(eng, eng_dir)
                self.assertEqual(meta["source"], "local")
                self.assertEqual(strata_setup.engine_exe(eng), str(eng_dir / EXE))  # the run config runs the local binary
            strata_setup.SHAPE_ENGINE.clear()

    def test_a_missing_engine_is_compiled_without_build(self):
        """No download is hosted for a shape engine: none in place means the source compiles, --build or not."""
        import setup as strata_setup
        from strata_control import shape_engine as SE

        with tempfile.TemporaryDirectory() as td:
            eng_dir = Path(td) / "engine-q4_lite"
            eng_dir.mkdir(parents=True)
            (eng_dir / EXE).write_bytes(b"ELF")
            (eng_dir / "BUILD.json").write_text(
                json.dumps({"version": "local", "backend": "cuda", "source": "local", "shape": "q4_lite", "entrypoint": EXE}),
                encoding="utf-8")
            strata_setup.SHAPE_ENGINE.clear()
            strata_setup.SHAPE_ENGINE["shape"] = "q4_lite"
            a = SimpleNamespace(build=False, yes=True)
            with mock.patch.object(strata_setup, "CONTROL", False), \
                 mock.patch.object(SE, "installed", return_value=[]), \
                 mock.patch.object(strata_setup, "build_shape_engine", return_value=eng_dir) as bmock, \
                 mock.patch.object(strata_setup, "shape_engine_fetch", side_effect=AssertionError("must not fetch")), \
                 mock.patch.object(strata_setup, "cuda_lib_dirs", return_value=[]):
                _llama, eng, _meta, _libs, _gpu, _vis = strata_setup.shape_engine_step(a, {"index": 0}, "none", hip=False)
                self.assertTrue(bmock.called)
                self.assertEqual(eng, eng_dir)
            strata_setup.SHAPE_ENGINE.clear()

    def test_an_installed_component_does_not_replace_the_local_build(self):
        """No built engine is hosted, and a component of another version says nothing about this source tree: a
        checkout compiles its own engine (--build or not) even when the component folder holds one."""
        import setup as strata_setup
        from strata_control import shape_engine as SE

        with tempfile.TemporaryDirectory() as td:
            eng_dir = Path(td) / "engine-q4_lite"
            eng_dir.mkdir(parents=True)
            (eng_dir / EXE).write_bytes(b"ELF")
            (eng_dir / "BUILD.json").write_text(
                json.dumps({"version": "local", "backend": "cuda", "source": "local", "shape": "q4_lite", "entrypoint": EXE}),
                encoding="utf-8")
            strata_setup.SHAPE_ENGINE.clear()
            strata_setup.SHAPE_ENGINE["shape"] = "q4_lite"
            a = SimpleNamespace(build=False, yes=True)
            with mock.patch.object(strata_setup, "CONTROL", False), \
                 mock.patch.object(SE, "installed", return_value=[SimpleNamespace(version="0.1.83")]), \
                 mock.patch.object(strata_setup, "build_shape_engine", return_value=eng_dir) as bmock, \
                 mock.patch.object(strata_setup, "shape_engine_fetch", side_effect=AssertionError("must not fetch")), \
                 mock.patch.object(strata_setup, "cuda_lib_dirs", return_value=[]):
                _llama, eng, _meta, _libs, _gpu, _vis = strata_setup.shape_engine_step(a, {"index": 0}, "none", hip=False)
                self.assertTrue(bmock.called)                          # the component is there: the build path still runs
                self.assertEqual(eng, eng_dir)                         # and its stamp decides: skip the compile or run it
            strata_setup.SHAPE_ENGINE.clear()

    def test_a_build_that_cannot_run_stops_setup(self):
        """There is no hosted engine to fall back to: a build that cannot run here ends the run with its guidance."""
        import setup as strata_setup

        with tempfile.TemporaryDirectory() as td:
            strata_setup.SHAPE_ENGINE.clear()
            strata_setup.SHAPE_ENGINE["shape"] = "q4_lite"
            a = SimpleNamespace(build=False, yes=True)
            with mock.patch.object(strata_setup, "CONTROL", False), \
                 mock.patch.object(strata_setup, "build_shape_engine", side_effect=SystemExit(1)), \
                 mock.patch.object(strata_setup, "shape_engine_fetch", side_effect=AssertionError("must not fetch")):
                with self.assertRaises(SystemExit):
                    strata_setup.shape_engine_step(a, {"index": 0}, "none", hip=False)
            strata_setup.SHAPE_ENGINE.clear()

    def test_allow_no_engine_keeps_the_model_only_install(self):
        """STRATA_ALLOW_NO_ENGINE=1: the model is downloaded and prepared without the engine, set up later."""
        import setup as strata_setup

        with tempfile.TemporaryDirectory() as td:
            strata_setup.SHAPE_ENGINE.clear()
            strata_setup.SHAPE_ENGINE["shape"] = "q4_lite"
            a = SimpleNamespace(build=False, yes=True)
            with mock.patch.object(strata_setup, "CONTROL", False), \
                 mock.patch.object(strata_setup, "build_shape_engine", side_effect=SystemExit(1)), \
                 mock.patch.object(strata_setup, "shape_engine_fetch", side_effect=AssertionError("must not fetch")), \
                 mock.patch.dict(os.environ, {"STRATA_ALLOW_NO_ENGINE": "1"}), \
                 mock.patch.object(strata_setup, "warn"):
                _llama, _eng, meta, _libs, _gpu, _vis = strata_setup.shape_engine_step(a, {"index": 0}, "none", hip=False)
                self.assertEqual(meta["component"], "missing")
            strata_setup.SHAPE_ENGINE.clear()

    def test_a_mac_fetches_a_missing_engine_instead_of_compiling(self):
        """The q4_lite build path has no Metal branch: a Mac without --build fetches like before."""
        import setup as strata_setup
        from strata_control import shape_engine as SE

        with tempfile.TemporaryDirectory() as td:
            strata_setup.SHAPE_ENGINE.clear()
            strata_setup.SHAPE_ENGINE["shape"] = "q4_lite"
            a = SimpleNamespace(build=False, yes=True)
            with mock.patch.object(strata_setup, "CONTROL", False), \
                 mock.patch.object(strata_setup.sys, "platform", "darwin"), \
                 mock.patch.object(SE, "installed", return_value=[]), \
                 mock.patch.object(strata_setup, "build_shape_engine", side_effect=AssertionError("must not build")), \
                 mock.patch.object(strata_setup, "shape_engine_fetch", return_value=None) as fmock:
                _llama, _eng, meta, _libs, _gpu, _vis = strata_setup.shape_engine_step(a, {"index": 0}, "none", hip=False)
                self.assertTrue(fmock.called)
                self.assertEqual(meta["component"], "missing")
            strata_setup.SHAPE_ENGINE.clear()

    def test_intel_arc_keeps_the_component_path(self):
        """--backend sycl has no branch in the shape build: the component path stays, --build or not."""
        import setup as strata_setup

        with tempfile.TemporaryDirectory() as td:
            strata_setup.SHAPE_ENGINE.clear()
            strata_setup.SHAPE_ENGINE["shape"] = "q4_lite"
            a = SimpleNamespace(build=False, yes=True, backend="sycl")
            with mock.patch.object(strata_setup, "CONTROL", False), \
                 mock.patch.object(strata_setup, "build_shape_engine", side_effect=AssertionError("must not build")), \
                 mock.patch.object(strata_setup, "shape_engine_fetch", return_value=None) as fmock:
                _llama, _eng, meta, _libs, _gpu, _vis = strata_setup.shape_engine_step(a, {"index": 0}, "none", hip=False)
                self.assertTrue(fmock.called)
                self.assertEqual(meta["component"], "missing")
            strata_setup.SHAPE_ENGINE.clear()

    def test_a_run_with_pictures_off_compiles_no_reader(self):
        import setup as strata_setup

        with tempfile.TemporaryDirectory() as td:
            eng_dir = Path(td) / "engine-q4_lite"
            eng_dir.mkdir(parents=True)
            (eng_dir / EXE).write_bytes(b"ELF")
            (eng_dir / "BUILD.json").write_text(
                json.dumps({"version": "local", "backend": "cuda", "source": "local", "shape": "q4_lite", "entrypoint": EXE}),
                encoding="utf-8")
            strata_setup.SHAPE_ENGINE.clear()
            strata_setup.SHAPE_ENGINE["shape"] = "q4_lite"
            a = SimpleNamespace(build=True, yes=True, _qwen4_images=False)          # install_qwen4's decision: pictures off
            with mock.patch.object(strata_setup, "CONTROL", False), \
                 mock.patch.object(strata_setup, "build_shape_engine", return_value=eng_dir) as bmock, \
                 mock.patch.object(strata_setup, "cuda_lib_dirs", return_value=[]):
                strata_setup.shape_engine_step(a, {"index": 0}, "none", hip=False)
                self.assertFalse(bmock.call_args.kwargs["images"])                  # the run's decision reaches the build
            strata_setup.SHAPE_ENGINE.clear()


class BuildShapeEngineQ4Lite(unittest.TestCase):
    """build_shape_engine("q4_lite", ...) with every external tool faked: the cmake commands are recorded, the
    binaries they would produce are written where the code copies them from."""

    def setUp(self):
        import setup as strata_setup
        self.setup = strata_setup
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        td = Path(self._tmp.name)
        self.src = td / "engine"                       # the engine source tree
        self.src.mkdir()
        (self.src / "CMakeLists.txt").write_text("project(strata)")
        self.home = td / "home"
        self.root = td / "root"                        # the build tree: tools/vision's output goes under it
        (self.root / "tools" / "vision").mkdir(parents=True)
        self.run_calls: list[list[str]] = []
        self.vision_calls: list[tuple] = []

        def fake_run(cmd):
            self.run_calls.append([str(x) for x in cmd])
            if any(str(x) == "--build" for x in cmd):  # the engine compile: the binary appears where CMake leaves it
                d = self.src / "build-q4_lite"
                d.mkdir(parents=True, exist_ok=True)
                (d / EXE).write_bytes(b"ELF --moe-top-k --moe-topk-norm-calibration")

        def fake_cmake_build(csrc, bdir, target, defs, vcvars, bat_name):
            if target == "strata-vision":              # the CPU image reader's compile
                self.vision_calls.append((Path(csrc), Path(bdir), target, list(defs)))
                (Path(bdir) / "bin").mkdir(parents=True, exist_ok=True)
                (Path(bdir) / "bin" / VEXE).write_bytes(b"ELF")

        self.patches = [
            mock.patch.object(strata_setup, "engine_src", return_value=self.src),
            mock.patch.object(strata_setup, "home", return_value=self.home),
            mock.patch.object(strata_setup, "ROOT", self.root),
            mock.patch.object(strata_setup, "source_hash", return_value="fake-vsrc"),
            mock.patch.object(strata_setup, "ensure_build_tools", return_value=("/venv/bin/cmake", "/venv/bin/ninja")),
            mock.patch.object(strata_setup, "find_vcvars", return_value=None),
            mock.patch.object(strata_setup, "shape_engine_cuda_defs",
                              return_value=["-DCMAKE_CUDA_ARCHITECTURES=86", "-DCMAKE_CUDA_COMPILER=/fake/nvcc"]),
            mock.patch.object(strata_setup, "run", side_effect=fake_run),
            mock.patch.object(strata_setup, "cmake_build", side_effect=fake_cmake_build),
        ]
        for p in self.patches:
            p.start()
            self.addCleanup(p.stop)

    def build(self, images=True):
        return self.setup.build_shape_engine("q4_lite", {"index": 0, "arch": 86}, hip=False, cuda_tk=13, yes=True, images=images)

    def test_the_q4_lite_geometry_flag_and_the_strata_target(self):
        eng = self.build()
        self.assertEqual(eng, self.home / "engine-q4_lite")
        self.assertTrue((eng / EXE).is_file())
        meta = json.loads((eng / "BUILD.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["shape"], "q4_lite")
        self.assertEqual(meta["source"], "local")
        self.assertEqual(meta["entrypoint"], EXE)
        configure, build = self.run_calls[0], self.run_calls[1]
        self.assertEqual(configure[0], "/venv/bin/cmake")                   # the venv's cmake, as ensure_build_tools finds it
        self.assertEqual(configure[configure.index("-G") + 1], "Ninja")
        self.assertIn("-DCMAKE_MAKE_PROGRAM=/venv/bin/ninja", configure)    # the venv's ninja is not on PATH: cmake is told where it is
        self.assertIn("-DSTRATA_GEOMETRY=q4_lite", configure)               # the geometry of Qwen4-35B-A3B
        self.assertIn("-DSTRATA_ENABLE_CUDA=ON", configure)
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=86", configure)
        self.assertEqual(build[build.index("--target") + 1], "strata")      # the main program, not a separate shape one

    def test_the_cpu_image_reader_is_built_beside_the_engine(self):
        eng = self.build()
        self.assertTrue((eng / VEXE).is_file())                             # the reader the Qwen4 flow looks for
        meta = json.loads((eng / "BUILD.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["vision"], "cpu")
        self.assertEqual(meta["vision_src"], "fake-vsrc")
        self.assertEqual(len(self.vision_calls), 1)
        csrc, bdir, target, defs = self.vision_calls[0]
        self.assertEqual((csrc, target), (self.root / "tools" / "vision", "strata-vision"))
        self.assertEqual(bdir, self.root / "build-vision")
        self.assertIn("-DSTRATA_VISION_CUDA=OFF", defs)                     # the CPU reader: no CUDA, no toolkit needed
        self.assertIn("-DSTRATA_PORTABLE=OFF", defs)

    def test_a_second_run_keeps_the_reader_of_the_same_source(self):
        self.build()
        self.assertEqual(len(self.vision_calls), 1)
        runs = len(self.run_calls)
        eng = self.build()                                                  # the engine is already this source:
        self.assertTrue((eng / VEXE).is_file())                             # the reader of the same source is kept,
        self.assertEqual(len(self.vision_calls), 1)                         # and nothing is compiled at all
        self.assertEqual(len(self.run_calls), runs)

    def test_a_changed_reader_source_is_recompiled(self):
        self.build()
        self.setup.source_hash.return_value = "fake-vsrc-2"
        self.build()
        self.assertEqual(len(self.vision_calls), 2)

    def test_a_source_version_bump_recompiles(self):
        self.build()
        with mock.patch.object(self.setup, "source_version", return_value="0.1.81"):
            self.build()                                                    # the stamp's version is no longer this source's
        self.assertEqual(len(self.run_calls), 4)                            # configure + build ran again

    def test_the_stamp_records_the_moe_top_k_feature(self):
        eng = self.build()
        meta = json.loads((eng / "BUILD.json").read_text(encoding="utf-8"))
        self.assertIs(meta["moe_top_k"], True)                              # the routed-expert override (#9554) is in this build

    def test_a_binary_without_moe_top_k_is_rebuilt_even_when_the_stamp_matches(self):
        eng = self.build()
        runs = len(self.run_calls)
        (eng / EXE).write_bytes(b"ELF")                                     # a binary from before #9554, beside a matching stamp
        self.build()
        self.assertEqual(len(self.run_calls), runs + 2)                     # configure + build ran again: the probe caught it

    def test_the_stamp_records_the_version_the_source_and_the_cards(self):
        import setup as strata_setup
        eng = self.build()
        meta = json.loads((eng / "BUILD.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["version"], strata_setup.source_version())    # the CMake project version, not "local"
        self.assertEqual(meta["source"], "local")
        self.assertEqual(meta["src"], "fake-vsrc")
        self.assertEqual(meta["backend"], "cuda")
        self.assertIn("archs", meta)

    def test_pictures_off_compiles_no_reader(self):
        eng = self.build(images=False)                          # the run's pictures decision was off (--vision no / the question's n)
        self.assertTrue((eng / EXE).is_file())                  # the engine is still built
        self.assertFalse((eng / VEXE).exists())
        self.assertEqual(self.vision_calls, [])
        meta = json.loads((eng / "BUILD.json").read_text(encoding="utf-8"))
        self.assertNotIn("vision", meta)

    def test_a_shape_without_a_local_build_is_not_compiled(self):
        # flash_next is the default geometry of the main engine (engine_step / build_engine), not a shape engine
        self.assertIsNone(self.setup.build_shape_engine("flash_next", {"index": 0, "arch": 86}, hip=False, cuda_tk=13, yes=True))


class Qwen4EngineResultRestoresLocalExe(unittest.TestCase):
    """The dispatch clears SHAPE_ENGINE after engine_first ran; qwen4_engine_result must put the
    local binary's path back, or the config names the component and the start looks for a
    package that was never fetched (found by the 12 GB manual setup run)."""

    def setUp(self):
        import setup as strata_setup
        self.setup = strata_setup
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.addCleanup(self.setup.SHAPE_ENGINE.clear)
        self.eng = Path(self._tmp.name) / "engine-q4_lite"
        self.eng.mkdir()
        (self.eng / EXE).write_bytes(b"ELF")

    def result(self, program=None):
        from types import SimpleNamespace
        a = SimpleNamespace(_qwen4_engine_first=(None, self.eng, {"source": "local", "version": "0.1.80"}, [], {}, "none"))
        self.setup.SHAPE_ENGINE.clear()
        self.setup.SHAPE_ENGINE["shape"] = "q4_lite"
        if program:
            self.setup.SHAPE_ENGINE["program"] = program
        res = self.setup.qwen4_engine_result(a, {}, False, [], 13)
        self.assertEqual(res[1], self.eng)
        return self.setup.SHAPE_ENGINE.get("local_exe")

    def test_the_local_binary_is_restored_for_the_strata_paths(self):
        self.assertEqual(self.result(), str(self.eng / EXE))

    def test_the_standalone_host_path_keeps_the_component_reference(self):
        self.assertIsNone(self.result(program="strata-q4-lite"))


class BuildShapeEngineQ4LiteHip(unittest.TestCase):
    """The AMD path (hip=True): the HIP toolchain is set up as build_engine_hip sets it - rocm_root (the system's
    ROCm, else AMD's TheRock wheels fetched into .venv), the compiler and the library folders given to cmake, and the
    build environment (ROCM_PATH, HIP_PATH, ...) - so `--build` on an AMD card fetches its toolchain and compiles.
    The ROCm library folders go into BUILD.json: a start that did not compile here (the skip) must still find
    libhipblas and friends, so they travel in the run config, not in the setup process's environment."""

    ROCM_LIBS = ["/opt/rocm/lib", "/venv/site-packages/_rocm_sdk_libraries_gfx103X_all/lib"]

    def setUp(self):
        import setup as strata_setup
        self.setup = strata_setup
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        td = Path(self._tmp.name)
        self.src = td / "engine"
        self.src.mkdir()
        (self.src / "CMakeLists.txt").write_text("project(strata)")
        self.home = td / "home"
        self.root = td / "root"
        (self.root / "tools" / "vision").mkdir(parents=True)
        self.rocm = Path("/opt/rocm")
        self.run_calls: list[list[str]] = []
        self.vision_calls: list[list[str]] = []

        def fake_run(cmd):
            self.run_calls.append([str(x) for x in cmd])
            if any(str(x) == "--build" for x in cmd):        # the compile: the binary appears where CMake leaves it
                d = self.src / "build-q4_lite"
                d.mkdir(parents=True, exist_ok=True)
                (d / EXE).write_bytes(b"ELF --moe-top-k --moe-topk-norm-calibration")

        def fake_cmake_build(csrc, bdir, target, defs, vcvars, bat_name):
            if target == "strata-vision":                    # the CPU image reader, as in the CUDA path
                self.vision_calls.append([str(x) for x in [csrc, bdir, target, *defs]])
                (Path(bdir) / "bin").mkdir(parents=True, exist_ok=True)
                (Path(bdir) / "bin" / VEXE).write_bytes(b"ELF")

        self.patches = [
            mock.patch.object(strata_setup, "engine_src", return_value=self.src),
            mock.patch.object(strata_setup, "home", return_value=self.home),
            mock.patch.object(strata_setup, "ROOT", self.root),
            mock.patch.object(strata_setup, "source_hash", return_value="fake-vsrc"),
            mock.patch.object(strata_setup, "ensure_build_tools", return_value=("/venv/bin/cmake", "/venv/bin/ninja")),
            mock.patch.object(strata_setup.shutil, "which", side_effect=lambda n: "/usr/bin/g++" if n in ("c++", "g++") else None),
            mock.patch.object(strata_setup, "rocm_root", return_value=(self.rocm, self.ROCM_LIBS)),
            mock.patch.object(strata_setup, "rocm_clang", return_value=self.rocm / "llvm" / "bin" / "clang++"),
            mock.patch.dict(os.environ),
            mock.patch.object(strata_setup, "run", side_effect=fake_run),
            mock.patch.object(strata_setup, "cmake_build", side_effect=fake_cmake_build),
        ]
        for p in self.patches:
            p.start()
            self.addCleanup(p.stop)

    def build(self, images=True):
        return self.setup.build_shape_engine("q4_lite", {"index": 0, "arch": "gfx1030"}, hip=True, cuda_tk=None, yes=True, images=images)

    def test_the_hip_toolchain_is_configured_as_build_engine_hip_configures_it(self):
        eng = self.build()
        configure = self.run_calls[0]
        self.assertIn("-DSTRATA_GEOMETRY=q4_lite", configure)
        self.assertIn("-DSTRATA_ENABLE_HIP=ON", configure)
        self.assertIn("-DSTRATA_ENABLE_CUDA=OFF", configure)
        self.assertIn("-DCMAKE_HIP_ARCHITECTURES=gfx1030", configure)
        self.assertIn("-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++", configure)
        self.assertIn("-DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm", configure)
        prefix = next(d for d in configure if d.startswith("-DCMAKE_PREFIX_PATH="))
        self.assertIn("/opt/rocm", prefix)
        self.assertIn("_rocm_sdk_libraries_gfx103X_all", prefix)     # the card family's libraries, not another's
        hipflags = next(d for d in configure if d.startswith("-DCMAKE_HIP_FLAGS="))
        self.assertIn("--rocm-path=/opt/rocm", hipflags)
        self.assertIn("--rocm-device-lib-path=/opt/rocm/amdgcn/bitcode", hipflags)
        self.assertEqual(os.environ["ROCM_PATH"], "/opt/rocm")       # the build environment, as build_engine_hip sets it
        self.assertEqual(os.environ["HIP_PATH"], "/opt/rocm")
        self.assertEqual(os.environ["HIP_PLATFORM"], "amd")
        self.assertTrue((eng / EXE).is_file())
        self.assertTrue((eng / VEXE).is_file())                      # and the CPU reader beside it, as in the CUDA path

    def test_the_rocm_library_folders_are_recorded_for_the_start(self):
        eng = self.build(images=False)
        meta = json.loads((eng / "BUILD.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["lib_dirs"], self.ROCM_LIBS)           # serve puts them on the engine's library path

    def test_a_build_from_before_the_stamp_records_the_rocm_libraries(self):
        eng = self.build(images=False)
        meta = json.loads((eng / "BUILD.json").read_text(encoding="utf-8"))
        meta.pop("lib_dirs")                                         # a stamp from before the lib_dirs field
        (eng / "BUILD.json").write_text(json.dumps(meta), encoding="utf-8")
        runs = len(self.run_calls)
        eng = self.build(images=False)                               # the skip path puts the folders back
        self.assertEqual(len(self.run_calls), runs)
        self.assertIn("lib_dirs", json.loads((eng / "BUILD.json").read_text(encoding="utf-8")))

    def test_the_step_hands_the_recorded_library_folders_on(self):
        self.build(images=False)
        self.setup.SHAPE_ENGINE.clear()
        self.setup.SHAPE_ENGINE["shape"] = "q4_lite"
        a = SimpleNamespace(build=True, yes=True)
        with mock.patch.object(self.setup, "CONTROL", False):
            _llama, _eng, _meta, lib_dirs, _gpu, _vis = self.setup.shape_engine_step(a, {"index": 0, "arch": "gfx1030"}, "none", hip=True)
        self.assertEqual(lib_dirs, self.ROCM_LIBS)
        self.setup.SHAPE_ENGINE.clear()


if __name__ == "__main__":
    unittest.main()
