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
import types
import unittest
from unittest.mock import MagicMock, patch

from djl_python.rolling_batch import vllm_rolling_batch as rb


def _batch(engine_core):
    """A VLLMRollingBatch around a stand-in engine, without starting one."""
    batch = rb.VLLMRollingBatch.__new__(rb.VLLMRollingBatch)
    batch.engine = MagicMock(engine_core=engine_core)
    return batch


class TestEngineWatch(unittest.TestCase):

    def test_the_engine_is_dead_once_its_client_says_so(self):
        for dead in (False, True):
            with self.subTest(dead=dead):
                core = types.SimpleNamespace(resources=types.SimpleNamespace(
                    engine_dead=dead))

                self.assertIs(dead, _batch(core).is_engine_dead())

    def test_an_engine_without_the_flag_is_never_seen_dead(self):
        # the client of an engine core that runs in this process has no
        # resources, and a stand-in client has no real flag
        for core in (object(), MagicMock()):
            with self.subTest(core=type(core).__name__):
                self.assertFalse(_batch(core).is_engine_dead())

    def test_a_dead_engine_ends_the_process(self):
        batch = _batch(object())
        with patch.object(rb, "ENGINE_HEALTH_CHECK_INTERVAL_SECONDS", 0), \
                patch.object(batch, "is_engine_dead",
                             side_effect=[False, False, True]) as dead, \
                patch.object(rb, "kill_process_tree") as kill:
            batch.watch_engine()

        kill.assert_called_once_with(os.getpid())
        self.assertEqual(3, dead.call_count)

    def test_init_starts_watching_the_engine(self):
        with patch.object(rb, "VllmRbProperties") as properties, \
                patch.object(rb, "LLMEngine"), \
                patch.object(rb.RollingBatch, "__init__", return_value=None), \
                patch.object(rb.threading, "Thread") as thread:
            properties.return_value.enable_auto_tool_choice = False
            properties.return_value.enable_reasoning = False
            batch = rb.VLLMRollingBatch("some_model", {})

        thread.assert_called_once_with(target=batch.watch_engine,
                                       name="vllm-engine-watch",
                                       daemon=True)
        thread.return_value.start.assert_called_once_with()


if __name__ == '__main__':
    unittest.main()
