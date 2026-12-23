"""Qwen4-35B-A3B's poly engine: `--build` compiles the vendored strata-poly from engine-poly/ and installs it as
the component strata-poly - the source build is the first priority, because the fork's changes (the routed-expert
override #9554 first) live only in this tree - unless the installed component is already this exact source.

What these tests pin:
  * build_poly_engine configures CMake against engine-poly/ with the poly flags (-DSTRATA_GEOMETRY=q4_lite,
    -DSTRATA_BUILD_POLY=ON, -DSTRATA_NATIVE_EXPERTS=ON, CUDA) and builds the `strata-poly` target;
  * the result is installed beside the fetched components, as <version>-<platform>-cuda<toolkit>/, with the
    BUILD.json stamp (version, source hash, archs) and an engine-component.json manifest of every file's SHA-256
    that a start's resolve() verifies;
  * the skip: the installed component is this source (stamp source=local, same version and source hash, binary
    present and of this version, the cards covered) - then nothing is compiled; a source version bump, a changed
    source hash or a binary of another version compiles again;
  * the CPU image reader (tools/vision, no CUDA) is built beside it and kept while its source is unchanged when
    pictures are on; pictures off compiles no reader;
  * the installed component's runtime files (the CUDA libraries, the licences) are carried over to the new folder;
  * an AMD card has no local build (None, nothing compiled).
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

VEXE = "strata-vision.exe" if os.name == "nt" else "strata-vision"


class BuildPolyEngine(unittest.TestCase):
    """build_poly_engine with every external tool faked: the cmake commands are recorded, the binary they would
    produce is written where the code copies it from.  The component folder is a temp STRATA_COMPONENTS_DIR."""

    def setUp(self):
        import setup as strata_setup
        from strata_control import engine_component as ec
        self.setup = strata_setup
        self.ec = ec
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        td = Path(self._tmp.name)
        self.src = td / "engine-poly"                     # the vendored source tree
        for part in ("src", "include", "cmake"):
            (self.src / part).mkdir(parents=True)
        (self.src / "CMakeLists.txt").write_text("project(strata VERSION 0.1.67 LANGUAGES CXX)\n", encoding="utf-8")
        self.root = td / "root"                           # the build tree: tools/vision's output goes under it
        (self.root / "tools" / "vision").mkdir(parents=True)
        self.components = td / "components"
        self.run_calls: list[list[str]] = []
        self.vision_calls: list[tuple] = []

        def fake_run(cmd):
            self.run_calls.append([str(x) for x in cmd])
            if any(str(x) == "--build" for x in cmd):     # the engine compile: the binary appears where CMake leaves it
                d = self.src / "build-poly"
                d.mkdir(parents=True, exist_ok=True)
                (d / "strata-poly").write_bytes(b"\x7fELF fake engine=0.1.67 --moe-top-k --moe-topk-norm-calibration\n")

        def fake_cmake_build(csrc, bdir, target, defs, vcvars, bat_name):
            if target == "strata-vision":                 # the CPU image reader's compile
                self.vision_calls.append((Path(csrc), Path(bdir), target, list(defs)))
                (Path(bdir) / "bin").mkdir(parents=True, exist_ok=True)
                (Path(bdir) / "bin" / VEXE).write_bytes(b"\x7fELF vision\n")

        self.patches = [
            mock.patch.dict(os.environ, {"STRATA_COMPONENTS_DIR": str(self.components)}),
            mock.patch.object(strata_setup, "poly_src", return_value=self.src),
            mock.patch.object(strata_setup, "ROOT", self.root),
            mock.patch.object(strata_setup, "poly_source_hash", return_value="fake-src-hash"),
            mock.patch.object(strata_setup, "source_hash", return_value="fake-vsrc"),
            mock.patch.object(strata_setup, "gpus", return_value=[]),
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

    def build(self, images=True, hip=False):
        return self.setup.build_poly_engine({"index": 0, "arch": 86}, hip=hip, cuda_tk=13, yes=True, images=images)

    def folder(self, version="0.1.67"):
        return (self.components / "shapes" / "poly" / "engine"
                / f"{version}-{self.ec.host_platform()}-cuda-cuda13")

    def test_the_poly_flags_and_the_strata_poly_target(self):
        eng = self.build()
        self.assertEqual(eng, self.folder())
        self.assertTrue((eng / "strata-poly").is_file())
        configure, build = self.run_calls[0], self.run_calls[1]
        self.assertEqual(configure[0], "/venv/bin/cmake")                   # the venv's cmake, as ensure_build_tools finds it
        self.assertEqual(configure[configure.index("-S") + 1], str(self.src))   # the vendored tree, not engine/
        self.assertEqual(configure[configure.index("-B") + 1], str(self.src / "build-poly"))
        self.assertIn("-DSTRATA_GEOMETRY=q4_lite", configure)
        self.assertIn("-DSTRATA_NATIVE_EXPERTS=ON", configure)
        self.assertIn("-DSTRATA_BUILD_POLY=ON", configure)
        self.assertIn("-DSTRATA_BUILD_TESTS=OFF", configure)
        self.assertIn("-DSTRATA_ENABLE_CUDA=ON", configure)
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=86", configure)
        self.assertEqual(build[build.index("--target") + 1], "strata-poly")

    def test_the_component_folder_carries_a_stamp_and_a_verifiable_manifest(self):
        eng = self.build()
        meta = json.loads((eng / "BUILD.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["version"], "0.1.67")                         # the fork's cut, from the source's CMakeLists
        self.assertEqual(meta["source"], "local")
        self.assertEqual(meta["shape"], "poly")
        self.assertEqual(meta["entrypoint"], "strata-poly")
        self.assertEqual(meta["src"], "fake-src-hash")
        self.assertEqual(meta["backend"], "cuda")
        self.assertIs(meta["moe_top_k"], True)                             # the routed-expert override (#9554) is in this build
        self.assertIn("archs", meta)
        manifest = json.loads((eng / self.ec.MANIFEST).read_text(encoding="utf-8"))
        self.assertEqual((manifest["id"], manifest["name"], manifest["shape"]), ("strata-poly", "strata-poly", "poly"))
        self.assertEqual(manifest["version"], "0.1.67")
        self.assertEqual(manifest["archs"], ["sm_86"])
        self.assertEqual(manifest["build_id"], "local:fake-src-hash")
        self.assertIsNone(manifest.get("local"))                            # resolve picks it by version: no feed to protect
        paths = {f["path"] for f in manifest["files"]}
        self.assertIn("strata-poly", paths)
        self.assertIn("BUILD.json", paths)
        self.ec.verify(self.ec.read_manifest(eng, "strata-poly"), full=True)   # what a start runs

    def test_a_second_run_compiles_nothing(self):
        self.build()
        runs = len(self.run_calls)
        eng = self.build()
        self.assertEqual(len(self.run_calls), runs)                         # the stamp is this source: no cmake at all
        self.assertTrue((eng / "strata-poly").is_file())

    def test_a_source_version_bump_recompiles(self):
        self.build()
        with mock.patch.object(self.setup, "poly_source_version", return_value="0.1.81"):
            eng = self.build()                                              # the stamp's version is no longer this source's
        self.assertEqual(len(self.run_calls), 4)                            # configure + build ran again
        self.assertTrue((self.folder("0.1.81") / "strata-poly").is_file())
        self.assertTrue((eng / "strata-poly").is_file())

    def test_a_binary_without_moe_top_k_is_rebuilt_even_when_the_stamp_matches(self):
        eng = self.build()
        runs = len(self.run_calls)
        (eng / "strata-poly").write_bytes(b"\x7fELF fake engine=0.1.67\n")  # a binary from before #9554, beside a matching stamp
        self.build()
        self.assertEqual(len(self.run_calls), runs + 2)                     # configure + build ran again: the probe caught it

    def test_a_changed_source_hash_recompiles(self):
        self.build()
        self.setup.poly_source_hash.return_value = "fake-src-hash-2"
        self.build()
        self.assertEqual(len(self.run_calls), 4)

    def test_a_binary_of_another_version_is_compiled_again(self):
        eng = self.build()
        (eng / "strata-poly").write_bytes(b"\x7fELF fake engine=0.1.60\n")  # a build that stopped: the old binary beside a new stamp
        self.build()
        self.assertEqual(len(self.run_calls), 4)

    def test_the_cpu_image_reader_is_built_beside_the_engine_and_kept(self):
        eng = self.build()
        self.assertTrue((eng / VEXE).is_file())
        meta = json.loads((eng / "BUILD.json").read_text(encoding="utf-8"))
        self.assertEqual((meta["vision"], meta["vision_src"]), ("cpu", "fake-vsrc"))
        self.assertEqual(len(self.vision_calls), 1)
        csrc, bdir, target, defs = self.vision_calls[0]
        self.assertEqual((csrc, target), (self.root / "tools" / "vision", "strata-vision"))
        self.assertIn("-DSTRATA_VISION_CUDA=OFF", defs)
        runs = len(self.run_calls)
        self.build()                                                        # the reader of the same source is kept
        self.assertEqual(len(self.vision_calls), 1)
        self.assertEqual(len(self.run_calls), runs)

    def test_pictures_off_compiles_no_reader(self):
        eng = self.build(images=False)
        self.assertTrue((eng / "strata-poly").is_file())
        self.assertFalse((eng / VEXE).exists())
        self.assertEqual(self.vision_calls, [])
        meta = json.loads((eng / "BUILD.json").read_text(encoding="utf-8"))
        self.assertNotIn("vision", meta)

    def test_the_installed_components_runtime_files_are_carried_over(self):
        old = self.folder("0.1.66")
        old.mkdir(parents=True)
        (old / "strata-poly").write_bytes(b"\x7fELF old\n")
        (old / "libcudart.so.13").write_bytes(b"lib\n")
        (old / "SYSTEM-LIBS.txt").write_text("libcuda.so.1\n", encoding="utf-8")
        (old / "licenses").mkdir()
        (old / "licenses" / "nvidia-cuda-runtime.txt").write_text("licence\n", encoding="utf-8")
        (old / VEXE).write_bytes(b"\x7fELF old reader\n")                  # not carried: a build gets its reader from this tree
        with mock.patch.object(self.ec, "resolve", return_value=SimpleNamespace(root=old)):
            eng = self.build(images=False)
        self.assertEqual(eng, self.folder())
        self.assertTrue((eng / "libcudart.so.13").is_file())
        self.assertTrue((eng / "SYSTEM-LIBS.txt").is_file())
        self.assertTrue((eng / "licenses" / "nvidia-cuda-runtime.txt").is_file())
        self.assertFalse((eng / VEXE).exists())

    def test_an_amd_card_has_no_local_build(self):
        self.assertIsNone(self.build(hip=True))
        self.assertEqual(self.run_calls, [])


class PolyVersionReaders(unittest.TestCase):
    def setUp(self):
        import setup as strata_setup
        self.setup = strata_setup
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.src = Path(self._tmp.name) / "engine-poly"
        self.src.mkdir()
        (self.src / "CMakeLists.txt").write_text("project(strata VERSION 0.1.67 LANGUAGES CXX)\n", encoding="utf-8")
        self._p = mock.patch.object(strata_setup, "poly_src", return_value=self.src)
        self._p.start()
        self.addCleanup(self._p.stop)

    def test_the_source_version_is_the_projects(self):
        self.assertEqual(self.setup.poly_source_version(), "0.1.67")

    def test_the_binary_version_is_read_without_running_it(self):
        exe = self.src / "strata-poly"
        exe.write_bytes(b"\x7fELF INFO ... engine=0.1.67\n")
        self.assertEqual(self.setup.poly_binary_version(exe), "0.1.67")
        (self.src / "none").write_bytes(b"\x7fELF\n")
        self.assertIsNone(self.setup.poly_binary_version(self.src / "none"))


class PolyInstallBuildFirst(unittest.TestCase):
    """install_qwen4_poly's gate: with `--build` outside the app the source build is the first priority (the fork's
    changes live only in engine-poly/), and in the app (CONTROL) nothing is compiled."""

    def setUp(self):
        import setup as strata_setup
        from strata_control import engine_component as ec
        self.ec = ec
        self.setup = strata_setup
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        td = Path(self._tmp.name)
        (td / "models").mkdir()
        self.a = types.SimpleNamespace(model=strata_setup.qwen4_family.GGUF_BUILD, context=262144, kv="q8_0",
                                       yes=True, vision=True, mtp=None, moe_top_k=None,
                                       moe_topk_norm_calibration=None, no_start=True, build=True,
                                       host=None, api_key=None, browser=None, gguf_dir=None, _roles=None,
                                       vram_reserve_mib=None, gpu=None)
        self.calls: list[str] = []

        def fake_fetch(a, what, folder, own, model, **kw):
            p = td / f"{what}.gguf"
            p.write_bytes(b"gguf")
            return p

        self.patches = [
            mock.patch.object(strata_setup, "home", return_value=td),
            mock.patch.object(strata_setup, "CONTROL", False),
            mock.patch.object(ec, "resolve", return_value=SimpleNamespace(exe=td / "strata-poly", version="0.1.67",
                                                                          platform="linux-x86_64", backend="cuda")),
            mock.patch.object(strata_setup, "qwen4_vision_wanted", return_value=True),
            mock.patch.object(strata_setup, "moe_override_choice", return_value=(None, None)),
            mock.patch.object(strata_setup.qwen4_fit, "contexts_for", return_value=[262144]),
            mock.patch.object(strata_setup.qwen4_fit, "max_context_for", return_value=262144),
            mock.patch.object(strata_setup, "run_tag", return_value="qwen4-35b-a3b-ud"),
            mock.patch.object(strata_setup, "qwen4_folder", return_value=td / "models"),
            mock.patch.object(strata_setup, "data_folder_for", return_value=(td, td)),
            mock.patch.object(strata_setup, "qwen4_gguf_fetch", side_effect=fake_fetch),
            mock.patch.object(strata_setup.qwen4_family, "write_uniform_profile", lambda *a, **kw: None),
            mock.patch.object(strata_setup, "run", lambda *a, **kw: None),
            mock.patch.object(strata_setup, "build_poly_engine",
                              side_effect=lambda *a, **kw: self.calls.append("build") or td),
            mock.patch.object(strata_setup, "write_setup_config", lambda *a, **kw: self.calls.append("config")),
            mock.patch.object(strata_setup, "write_run_script", lambda *a, **kw: td / "run.sh"),
        ]
        for p in self.patches:
            p.start()
            self.addCleanup(p.stop)

    def install(self):
        return self.setup.install_qwen4_poly(self.a, "qwen4", {"arch": "qwen4exp_q4_lite"}, {"index": 0, "arch": 86},
                                             False, False, 13, 8099, None, vram_gib=8, ram_gib=91,
                                             unified=False, backend="cuda")

    def test_build_compiles_the_engine_before_writing_the_config(self):
        self.assertEqual(self.install(), 0)
        self.assertEqual(self.calls, ["build", "config"])          # the source build is the first priority

    def test_the_build_runs_without_build_too(self):
        self.a.build = False                                       # a brand-new PC has no component and no feed:
        self.assertEqual(self.install(), 0)                        # the source build is not optional for poly
        self.assertEqual(self.calls, ["build", "config"])

    def test_no_component_and_no_compile_possible_says_so(self):
        from strata_control import engine_component as ec
        with mock.patch.object(ec, "resolve", side_effect=OSError("nothing installed")):
            with self.assertRaises(SystemExit):
                self.install()

    def test_in_the_app_nothing_is_compiled(self):
        with mock.patch.object(self.setup, "CONTROL", True):
            self.assertEqual(self.install(), 0)
        self.assertEqual(self.calls, ["config"])                   # the config is written; the engine is not compiled

    def install_capturing(self, model):
        """install_qwen4_poly with the GGUF fetch returning the real file names and the config captured."""
        self.a.model = model
        captured = {}

        def fetch(a, what, folder, own, model, **kw):
            return Path(folder) / self.setup.qwen4_family.gguf_files(model)[what][0]

        with mock.patch.object(self.setup, "qwen4_gguf_fetch", side_effect=fetch), \
             mock.patch.object(self.setup, "write_setup_config",
                               side_effect=lambda path, cfg, *a, **kw: captured.update(cfg=cfg)):
            rc = self.setup.install_qwen4_poly(self.a, "qwen4", {"arch": "qwen4exp_q4_lite"},
                                               {"index": 0, "arch": 86}, False, False, 13, 8099, None,
                                               vram_gib=8, ram_gib=91, unified=False, backend="cuda")
        self.assertEqual(rc, 0)
        return captured["cfg"]

    def test_ud_q5_k_xl_names_the_q6_shard_2_explicitly(self):
        """strata-poly derives shard 2 from shard 1's name; UD-Q5_K_XL takes UD-Q6_K_XL's Q8_0 shard 2,
        so the config must pass it with --ple-gguf or the engine looks for a file that is not there."""
        cfg = self.install_capturing("UD-Q5_K_XL")
        self.assertIn("--ple-gguf", cfg["args"])
        ple = cfg["args"][cfg["args"].index("--ple-gguf") + 1]
        self.assertEqual(Path(ple).name, "Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf")

    def test_ud_q4_k_xl_needs_no_ple_gguf(self):
        cfg = self.install_capturing("UD-Q4_K_XL")                  # its own shard 2: the derived name works
        self.assertNotIn("--ple-gguf", cfg["args"])

    def test_hip_with_the_override_fails_plainly_instead_of_writing_a_config(self):
        """strata-poly is compiled from source on CUDA cards only: on AMD with --moe-top-k selected, the
        installed component may predate the override, so setup stops rather than writing a config whose
        engine would refuse the flag at start."""
        with mock.patch.object(self.setup, "moe_override_choice", return_value=(16, "token_alpha")), \
             mock.patch.object(self.setup, "build_poly_engine", return_value=None):
            with self.assertRaises(SystemExit):
                self.setup.install_qwen4_poly(self.a, "qwen4", {"arch": "qwen4exp_q4_lite"},
                                              {"index": 0, "arch": "gfx1100"}, True, False, None, 8099, None,
                                              vram_gib=8, ram_gib=91, unified=False, backend="hip")
        self.assertEqual(self.calls, [])                           # no build, no config


class ProfileMagic(unittest.TestCase):
    """The Strata engine reads the STRP v1 binary and nothing else: a text rank list in place is rewritten."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = Path(self._tmp.name) / "expert-profile-40x256.bin"

    def test_missing_and_text_are_not_ok_and_strp_is(self):
        from strata_control import qwen4_family
        self.assertFalse(qwen4_family.uniform_profile_ok(self.path))
        self.path.write_text("0 0 33.0\n0 2 28.0\n", encoding="utf-8")
        self.assertFalse(qwen4_family.uniform_profile_ok(self.path))
        qwen4_family.write_uniform_profile(self.path)
        self.assertTrue(qwen4_family.uniform_profile_ok(self.path))


if __name__ == "__main__":
    unittest.main()