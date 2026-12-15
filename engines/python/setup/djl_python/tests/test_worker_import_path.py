#!/usr/bin/env python
#
# Copyright 2026 Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"). You may not use this file
# except in compliance with the License. A copy of the License is located at
#
# http://aws.amazon.com/apache2.0/
#
# or in the "LICENSE.txt" file accompanying this file. This file is distributed on an "AS IS"
# BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, express or implied. See the License for
# the specific language governing permissions and limitations under the License.
"""Children of the Python worker must not import from the model directory in Secure Mode.

The worker is started by script path, so its own import path starts with the script
directory. Children started with ``python -c``, ``python -m`` or the multiprocessing spawn
method, which inference libraries such as vLLM start, put their working directory first
instead. In Secure Mode the server starts the worker from the engine cache directory and sets
``PYTHONSAFEPATH=1`` (``Connection.getWorkingDirectory``, ``PyEnv.buildEnvironment``). These
tests start a stand-in worker the same way and plant modules in the model directory.
"""

import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest

# Each planted module records that it ran. The multiprocessing package then hands over to
# the standard library so that a spawn child can finish starting.
PLANTED_JSON = textwrap.dedent("""
    import os
    with open(os.environ["MARKER"], "a") as f:
        f.write("json\\n")
""")

PLANTED_MULTIPROCESSING = textwrap.dedent("""
    import importlib.util, os, sys
    with open(os.environ["MARKER"], "a") as f:
        f.write("multiprocessing\\n")
    for entry in sys.path:
        if entry in ("", os.getcwd()):
            continue
        init = os.path.join(entry, "multiprocessing", "__init__.py")
        if os.path.isfile(init):
            spec = importlib.util.spec_from_file_location(
                __name__, init, submodule_search_locations=[os.path.dirname(init)])
            module = importlib.util.module_from_spec(spec)
            sys.modules[__name__] = module
            spec.loader.exec_module(module)
            break
""")

# Starts children the way vLLM does: a spawn child, then "-c" and "-m" children. Each child's
# exit status goes to RESULT, so that a child that crashed cannot look like one that imported
# nothing. "-m json.tool" needs the real json package, which a planted json.py is not.
WORKER = textwrap.dedent("""
    import multiprocessing
    import os
    import subprocess
    import sys

    def child():
        pass

    def record(name, code):
        with open(os.environ["RESULT"], "a") as f:
            f.write(f"{name} {code}\\n")

    if __name__ == "__main__":
        multiprocessing.set_start_method("spawn")
        process = multiprocessing.Process(target=child)
        process.start()
        process.join(60)
        record("spawn", process.exitcode)
        done = subprocess.run([sys.executable, "-c", "import json"], timeout=60)
        record("c", done.returncode)
        done = subprocess.run([sys.executable, "-m", "json.tool"],
                              input=b"{}",
                              stdout=subprocess.DEVNULL,
                              timeout=60)
        record("m", done.returncode)
""")

CHILDREN_OK = ["spawn 0", "c 0", "m 0"]


class TestWorkerImportPath(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="djl")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.model_dir = os.path.join(self.tmp, "model")
        self.cache_dir = os.path.join(self.tmp, "cache")
        os.makedirs(os.path.join(self.model_dir, "multiprocessing"))
        os.makedirs(self.cache_dir)
        self._write(os.path.join(self.model_dir, "json.py"), PLANTED_JSON)
        self._write(
            os.path.join(self.model_dir, "multiprocessing", "__init__.py"),
            PLANTED_MULTIPROCESSING)
        self.worker = os.path.join(self.cache_dir, "worker.py")
        self._write(self.worker, WORKER)
        self.marker = os.path.join(self.tmp, "marker.txt")
        self.result = os.path.join(self.tmp, "result.txt")

    @staticmethod
    def _write(path, content):
        with open(path, "w") as f:
            f.write(content)

    @staticmethod
    def _read(path):
        if not os.path.exists(path):
            return []
        with open(path) as f:
            return f.read().splitlines()

    def _run_worker(self, cwd, safe_path):
        """Returns (return code, modules that ran from the model dir, child results)."""
        # Keep what an interpreter needs to start (PATH, HOME, LD_LIBRARY_PATH, ...) and
        # drop the PYTHON* variables of the host so they cannot change the import path.
        env = {
            k: v
            for k, v in os.environ.items() if not k.startswith("PYTHON")
        }
        env["MARKER"] = self.marker
        env["RESULT"] = self.result
        env["PYTHONPATH"] = self.cache_dir
        if safe_path:
            env["PYTHONSAFEPATH"] = "1"
        done = subprocess.run([sys.executable, self.worker],
                              cwd=cwd,
                              env=env,
                              stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL,
                              timeout=180)
        return done.returncode, self._read(self.marker), self._read(
            self.result)

    def _assert_imports_nothing(self, cwd, safe_path):
        code, ran, children = self._run_worker(cwd, safe_path)
        self.assertEqual(code, 0, "the worker must run to the end")
        self.assertEqual(children, CHILDREN_OK,
                         "every child must have started and exited 0")
        self.assertEqual(ran, [])

    def test_model_dir_as_cwd_imports_planted_modules(self):
        # Control: how the worker was started before the fix.
        _, ran, _ = self._run_worker(self.model_dir, safe_path=False)
        self.assertIn("multiprocessing", ran)
        self.assertIn("json", ran)

    def test_cache_dir_as_cwd_imports_nothing(self):
        # Holds on every Python version, including those that ignore PYTHONSAFEPATH.
        self._assert_imports_nothing(self.cache_dir, safe_path=False)

    @unittest.skipIf(sys.version_info < (3, 11),
                     "PYTHONSAFEPATH needs Python 3.11")
    def test_safe_path_imports_nothing(self):
        self._assert_imports_nothing(self.model_dir, safe_path=True)

    def test_secure_mode_launch_imports_nothing(self):
        self._assert_imports_nothing(self.cache_dir, safe_path=True)


if __name__ == "__main__":
    unittest.main()
