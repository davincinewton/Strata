"""The pip stamp (sys.prefix/.strata-pip.json) is a cache, not a fact: what it claims but this interpreter does
not have is installed again (12-17: a venv whose cmake and ninja were gone still said "already installed", and
the build then failed "cmake / ninja not found after installing them")."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import setup  # noqa: E402


class PipStampIsACache(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.prefix = Path(self._tmp.name)
        self.stamp = self.prefix / ".strata-pip.json"
        self.patches = [
            mock.patch.object(sys, "prefix", str(self.prefix)),
            mock.patch.object(setup, "CONTROL", False),
        ]
        for p in self.patches:
            p.start()
            self.addCleanup(p.stop)

    def test_a_stamp_claiming_a_missing_package_installs_it_again(self):
        self.stamp.write_text(json.dumps(["cmake==4.4.3"]), encoding="utf-8")
        self.stamp.with_name(self.stamp.name + ".os").write_text(sys.platform, encoding="utf-8")
        runs: list[list[str]] = []
        with mock.patch.object(setup, "_installed", return_value=False), \
             mock.patch.object(setup, "run", side_effect=lambda cmd: runs.append([str(x) for x in cmd])), \
             mock.patch.object(setup, "say"):
            setup.pip_install(["cmake==4.4.3"], "CMake and Ninja build tools")
        self.assertEqual(len(runs), 1)
        self.assertIn("cmake==4.4.3", runs[0])
        self.assertIn("cmake==4.4.3", json.loads(self.stamp.read_text(encoding="utf-8")))

    def test_a_stamp_claiming_what_is_there_is_left_alone(self):
        self.stamp.write_text(json.dumps(["cmake==4.4.3"]), encoding="utf-8")
        self.stamp.with_name(self.stamp.name + ".os").write_text(sys.platform, encoding="utf-8")
        with mock.patch.object(setup, "_installed", return_value=True), \
             mock.patch.object(setup, "run", side_effect=AssertionError("must not install")), \
             mock.patch.object(setup, "say"):
            setup.pip_install(["cmake==4.4.3"], "CMake and Ninja build tools")


if __name__ == "__main__":
    unittest.main()