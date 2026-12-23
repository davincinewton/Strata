"""One component, two programs: the component strata-q4-lite holds `strata` (the qwen4exp engine at q4_lite: the Unsloth GGUF build) and `strata-q4-lite` (the standalone host:
the owner's .strata builds Compact / Balanced / Ultra).  A run config names the one it runs on: "component:strata-q4-lite" (the manifest's own program, byte for byte as before)
or "component:strata-q4-lite/strata-q4-lite".

What these tests pin:
  * expand: the second program is resolved from the same folder after the component's hashes and signature are checked; a package without it is the plain "needs a newer engine"
    refusal (ShapeEngineMissing, exit 5); the plain reference and the other components are unchanged; a bad program name never reaches the disk;
  * parsing: split_reference / reference_component / reference_program / program_reference, `.exe` dropped, a plain reference byte for byte; the updater reads the component of both;
  * the install test start asks the second program for `--version` and wants its own name first (Ling's pattern); a package without it still installs;
  * qwen4_family: exe_reference by build, program_of, engine_has_program (and QWEN4_STRATA_ENGINE_MIN), the catalog row's engine_has_program;
  * setup writes the exe by source; a package with only `strata` keeps the GGUF build working and a .strata build says it needs a newer engine.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "tools" / "packaging"))

import feed_tool  # noqa: E402
import package_engine  # noqa: E402
import setup  # noqa: E402
from strata_control import components, engine_component as ec, qwen4_family as F, shape_engine, updater  # noqa: E402
from tests.terminal import test_shape_engine as TS  # noqa: E402

SECOND = F.STRATA_PROGRAM
SUFFIX = ".exe" if os.name == "nt" else ""
SECOND_FILE = SECOND + SUFFIX
PLAIN = "component:strata-q4-lite"
HOST = "component:strata-q4-lite/strata-q4-lite"
CUDA = {"backend": "cuda"}


def build_two(parent: Path, version: str, key: dict, *, second: bool = True) -> Path:
    """A signed q4_lite package: `strata` always, `strata-q4-lite` when `second`."""
    src = parent / f"src-{version}"
    src.mkdir(parents=True)
    (src / TS.EXE).write_bytes(f"stub strata {version} ".encode() + b"x" * 100)
    if second:
        (src / SECOND_FILE).write_bytes(f"stub standalone host {version} ".encode() + b"y" * 100)
    (src / ("cudart64_13.dll" if os.name == "nt" else "libcudart.so.13")).write_bytes(b"a runtime library " * 50)
    out = parent / "built"
    out.mkdir(parents=True, exist_ok=True)
    folder = package_engine.build(src, "cuda", version, components.host_platform(), out, entry=TS.EXE, archs=("sm_86",), min_driver={"nvidia": "580.65"},
                                  build_id=f"two-{version}", variant="cuda13", shape=TS.SHAPE, include=[SECOND_FILE] if second else [])    # the packager takes the entrypoint and the libraries; the second program is --include'd
    feed_tool.sign_package(folder, key)
    return folder


class Installed(TS.Base):
    def setUp(self):
        super().setUp()
        patch = mock.patch.dict(os.environ, {"STRATA_QWEN4_ON_MAIN": "0"})       # these tests are about the standalone host: the route default (it reads this PC's card) stays out
        patch.start()
        self.addCleanup(patch.stop)

    def put(self, second: bool = True, version: str = "0.2.30") -> Path:
        """The package copied into <components>/shapes/q4_lite/engine/ (what the install leaves); returns its folder."""
        folder = build_two(self.root / f"two-{version}-{int(second)}", version, self.key, second=second)
        dest = self.comp / "shapes" / TS.SHAPE / "engine" / folder.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(folder, dest)
        return dest


class Expand(Installed):
    def test_the_second_program_is_the_sibling_of_the_first(self):
        folder = self.put()
        own = Path(ec.expand(PLAIN, CUDA))
        host = Path(ec.expand(HOST, CUDA))
        self.assertEqual(own, folder / TS.EXE)
        self.assertEqual(host, folder / SECOND_FILE)
        self.assertEqual(host.parent, own.parent)
        self.assertTrue(host.is_file())
        self.assertEqual(Path(ec.expand("component:strata-q4-lite/strata", CUDA)), own)       # the component's own program by name: the same file
        self.assertEqual(Path(ec.expand(HOST + ".exe", CUDA)), host)                          # a .exe spelling names the same program

    def test_every_file_is_checked_before_the_second_program_is_returned(self):
        folder = self.put()
        host = folder / SECOND_FILE
        host.write_bytes(b"z" * host.stat().st_size)                                           # the same size, other bytes: only the hash can tell
        with self.assertRaises(ec.EngineIntegrityError):
            ec.expand(HOST, CUDA)                                                              # the start path: full hash check
        with self.assertRaises(ec.EngineIntegrityError):
            ec.expand(PLAIN, CUDA)                                                             # the manifest covers the file, whichever program is asked for
        self.assertEqual(Path(ec.expand(HOST, CUDA, full=False)), host)                       # the quick look checks sizes only

    def test_a_package_without_the_second_program_says_it_needs_a_newer_engine(self):
        self.put(second=False)
        self.assertTrue(Path(ec.expand(PLAIN, CUDA)).is_file())                                # the GGUF build keeps working
        with self.assertRaises(shape_engine.ShapeEngineMissing) as caught:
            ec.expand(HOST, CUDA)
        exc = caught.exception
        self.assertIsInstance(exc, ec.EngineMissing)
        self.assertEqual(exc.exit_code, 5)
        self.assertIn("needs a newer engine", str(exc))
        self.assertIn("Qwen4-35B-A3B", str(exc))
        self.assertIn("strata update", str(exc))
        self.assertNotIn("q4_lite", str(exc))
        self.assertEqual(str(exc), shape_engine.needs_newer_words("q4_lite"))
        with self.assertRaises(shape_engine.ShapeEngineMissing) as titled:                    # a title in the config does not change the Qwen4 sentence
            ec.expand(HOST, {**CUDA, "shape_title": "Some Title"})
        self.assertIn("Qwen4-35B-A3B", str(titled.exception))

    def test_no_engine_installed_is_still_the_old_plain_refusal(self):
        with self.assertRaises(shape_engine.ShapeEngineMissing) as caught:
            ec.expand(HOST, CUDA)
        self.assertIn("never downloads", str(caught.exception))
        self.assertNotIn("needs a newer engine", str(caught.exception))

    def test_a_program_name_is_a_plain_file_name_and_only_a_shape_has_programs(self):
        self.put()
        for bad in ("component:strata-q4-lite/../strata", "component:strata-q4-lite/a/b", "component:strata-q4-lite/.hidden", "component:strata-q4-lite/x y"):
            with self.assertRaises(ec.EngineMissing, msg=bad):
                ec.expand(bad, CUDA)
        with self.assertRaises(ec.EngineMissing):
            ec.expand("component:strata-engine/strata", CUDA)                                  # the Strata engine's component has only its own program
        with self.assertRaises(ec.EngineMissing):
            ec.expand("component:strata-nonsense/strata", CUDA)
        self.assertTrue(Path(ec.expand("component:strata-q4-lite/", CUDA)).is_file())          # an empty program is the plain reference
        self.assertEqual(ec.expand("/some/path/strata-q4-lite"), "/some/path/strata-q4-lite")  # a path is untouched

    def test_the_strata_engine_and_the_other_shapes_are_untouched(self):
        self.put()
        strata = Path(ec.expand("component:strata-engine", CUDA))
        self.assertEqual(strata.parent.parent.name, "engine")
        self.assertEqual(self.strata_before, TS.tree(self.comp / "engine"))


class Parsing(unittest.TestCase):
    def test_split_reference(self):
        self.assertEqual(ec.split_reference(HOST), ("strata-q4-lite", "strata-q4-lite"))
        self.assertEqual(ec.split_reference(PLAIN), ("strata-q4-lite", ""))
        self.assertEqual(ec.split_reference("component:strata-engine"), ("strata-engine", ""))
        self.assertEqual(ec.split_reference("component:"), ("", ""))
        self.assertEqual(ec.split_reference(HOST + ".EXE"), ("strata-q4-lite", "strata-q4-lite"))
        self.assertEqual(ec.split_reference("C:/x/strata"), ("", ""))
        self.assertEqual(ec.split_reference(None), ("", ""))
        self.assertEqual((ec.reference_component(HOST), ec.reference_program(HOST)), ("strata-q4-lite", "strata-q4-lite"))
        self.assertEqual((ec.reference_component(PLAIN), ec.reference_program(PLAIN)), ("strata-q4-lite", ""))

    def test_a_plain_reference_is_byte_for_byte_what_it_was(self):
        for name in ("strata-engine", "strata-q4-lite", "strata-hy4", "strata-inkling", "strata-ling32"):
            self.assertEqual(ec.program_reference(name), "component:" + name)
            self.assertEqual(ec.program_reference(name, ""), "component:" + name)
        self.assertEqual(shape_engine.reference("q4_lite"), PLAIN)
        self.assertEqual(ec.program_reference("strata-q4-lite", "strata-q4-lite"), HOST)
        self.assertTrue(ec.is_reference(HOST))
        self.assertEqual(shape_engine.shape_of_component("strata-q4-lite"), "q4_lite")

    def test_the_updater_names_the_same_component_for_both(self):
        for exe in (PLAIN, HOST):
            self.assertEqual(updater._config_component_id({"exe": exe, "args": []}), "strata-q4-lite", exe)
            self.assertEqual(updater._config_component_id({"exe": exe, "arch": "qwen4exp_q4_lite"}), "strata-q4-lite", exe)
        self.assertEqual(updater._config_component_id({"exe": "component:strata-hy4", "args": []}), "strata-hy4")
        self.assertEqual(updater._config_component_id({"exe": "component:strata-engine", "args": []}), "strata-engine")


class TestStart(unittest.TestCase):
    """The install test start (shape_engine._test_start): `strata --version`, `strata --geometry`, and the second program's `--version` when it is in the package."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="strata-q4prog-")
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.exe = self.folder / TS.EXE
        self.exe.write_bytes(b"x")

    def run_with(self, answers: dict):
        """_test_start with subprocess.run answered by program name: {name: (returncode, stdout)}."""
        calls = []

        def fake(cmd, **kw):
            name = Path(cmd[0]).name
            name = name[:-4] if name.endswith(".exe") else name
            calls.append((name, cmd[1]))
            code, out = answers.get(name + " " + cmd[1], answers.get(name, (0, "")))
            return mock.Mock(returncode=code, stdout=out, stderr="")
        with mock.patch("subprocess.run", side_effect=fake):
            return shape_engine._test_start(self.exe, shape="q4_lite"), calls

    def good(self, **more):
        return {"strata --version": (0, "strata 0.2.30\n"), "strata --geometry": (0, "q4_lite\n"), **more}

    def test_a_package_with_both_programs_asks_each_for_its_version(self):
        (self.folder / SECOND_FILE).write_bytes(b"y")
        (result, calls) = self.run_with(self.good(**{"strata-q4-lite --version": (0, "strata-q4-lite 0.2.30\n")}))
        self.assertEqual(result, (True, "strata 0.2.30"))
        self.assertIn(("strata-q4-lite", "--version"), calls)
        self.assertIn(("strata", "--geometry"), calls)                                        # the existing check of `strata` stays

    def test_the_second_program_must_name_itself(self):
        (self.folder / SECOND_FILE).write_bytes(b"y")
        for answer in ((0, "strata 0.2.30\n"), (0, "strata-q4-lite-x 0.2.30\n"), (0, ""), (1, "strata-q4-lite 0.2.30\n")):
            (result, _) = self.run_with(self.good(**{"strata-q4-lite --version": answer}))
            self.assertEqual(result, (False, shape_engine.NO_SHAPE_ANSWER), answer)

    def test_a_package_without_the_second_program_still_installs(self):
        (result, calls) = self.run_with(self.good())
        self.assertEqual(result, (True, "strata 0.2.30"))
        self.assertNotIn(("strata-q4-lite", "--version"), calls)

    def test_the_first_program_is_still_checked_first(self):
        (self.folder / SECOND_FILE).write_bytes(b"y")
        (result, _) = self.run_with({"strata --version": (0, "strata 0.2.30\n"), "strata --geometry": (0, "q4_mid\n"),
                                     "strata-q4-lite --version": (0, "strata-q4-lite 0.2.30\n")})
        self.assertFalse(result[0])
        self.assertIn("different model shape", result[1])

    def test_other_shapes_have_no_extra_programs(self):
        self.assertEqual(shape_engine.extra_programs("q4_lite"), ("strata-q4-lite",))
        for shape in ("hy4", "inkling2", "ling32", "q4_mid", None):
            self.assertEqual(shape_engine.extra_programs(shape), ())
        self.assertEqual(shape_engine.exe_name("q4_lite"), TS.EXE)                           # the manifest's program stays `strata`


