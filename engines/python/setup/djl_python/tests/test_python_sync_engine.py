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

import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

import djl_python
from djl_python.python_sync_engine import PythonSyncEngine, is_dangling_worker


@unittest.skipUnless(os.path.exists("/proc/self/stat"), "requires procfs")
class TestDanglingWorker(unittest.TestCase):
    """Stale pid file handling (djl-serving#3098)."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.sock = os.path.join(self.tmp, "djl_sock.29876")
        self.pid_file = self.sock + ".pid"

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def start(self, *args):
        """Starts a childless process whose command line holds the given arguments."""
        p = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)", *args],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL)
        self.addCleanup(p.wait)
        self.addCleanup(p.kill)
        time.sleep(0.1)
        return p

    def write_pid_file(self, content, mtime):
        with open(self.pid_file, "w") as f:
            f.write(str(content))
        os.utime(self.pid_file, (mtime, mtime))

    def read_pid_file(self):
        with open(self.pid_file) as f:
            return f.read()

    def test_is_dangling_worker(self):
        p = self.start("/x/djl_python_engine.py", "--sock-name", self.sock)
        later = time.time() + 5
        self.assertTrue(is_dangling_worker(p.pid, self.sock, later))
        # the pid file is older than the process: the pid was reused
        self.assertFalse(
            is_dangling_worker(p.pid, self.sock,
                               time.time() - 3600))
        # a live sibling worker serving another socket
        self.assertFalse(is_dangling_worker(p.pid, self.sock + "1", later))
        # the start time can't be read
        with mock.patch("djl_python.python_sync_engine._process_start_time",
                        return_value=None):
            self.assertFalse(is_dangling_worker(p.pid, self.sock, later))

    def test_not_a_worker(self):
        later = time.time() + 5
        cases = [
            ["/x/other.py", "--sock-name", self.sock],  # not a python engine
            ["/x/djl_python_engine.py", "--sock-name"],  # no socket name
            ["/x/djl_python_engine.py", self.sock],  # no --sock-name
        ]
        for args in cases:
            p = self.start(*args)
            self.assertFalse(is_dangling_worker(p.pid, self.sock, later), args)

    def test_exited_process(self):
        p = subprocess.Popen(["true"])
        p.wait()
        self.assertFalse(is_dangling_worker(p.pid, self.sock, time.time() + 5))

    def test_never_self(self):
        # run in a process whose own command line matches the socket
        code = (
            "import os, sys, time\n"
            "from djl_python.python_sync_engine import is_dangling_worker\n"
            "dangling = is_dangling_worker(os.getpid(), sys.argv[3],"
            " time.time() + 5)\n"
            "sys.exit(3 if dangling else 0)")
        cmd = [
            sys.executable, "-c", code, "/x/djl_python_engine.py",
            "--sock-name", self.sock
        ]
        # run from the directory that holds djl_python, so "-c" can import it
        pkg_root = os.path.dirname(os.path.dirname(djl_python.__file__))
        r = subprocess.run(cmd, cwd=pkg_root, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_clean_up(self):
        engine = PythonSyncEngine.__new__(PythonSyncEngine)
        engine.sock_name = self.sock

        # a stale pid file whose pid now belongs to a live sibling worker
        sibling = self.start("/x/djl_python_engine.py", "--sock-name",
                             self.sock + "1")
        self.write_pid_file(sibling.pid, time.time() - 3600)
        open(self.sock, "w").close()
        engine.clean_up(self.sock)
        with self.assertRaises(subprocess.TimeoutExpired):
            sibling.wait(0.5)
        self.assertEqual(self.read_pid_file(), str(os.getpid()))
        self.assertFalse(os.path.exists(self.sock))

        # the dangling worker of this socket
        dangling = self.start("/x/djl_python_engine.py", "--sock-name",
                              self.sock)
        self.write_pid_file(dangling.pid, time.time())
        engine.clean_up(self.sock)
        self.assertEqual(dangling.wait(10), -signal.SIGKILL)
        self.assertEqual(self.read_pid_file(), str(os.getpid()))

        # a pid file that holds no pid
        self.write_pid_file("abc", time.time())
        engine.clean_up(self.sock)
        self.assertEqual(self.read_pid_file(), str(os.getpid()))


if __name__ == '__main__':
    unittest.main()
