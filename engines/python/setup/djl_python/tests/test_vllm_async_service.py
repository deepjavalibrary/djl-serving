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
import asyncio
import os
import tempfile
import unittest
from contextlib import ExitStack
from unittest.mock import AsyncMock, MagicMock, patch

from djl_python.lmi_vllm import vllm_async_service as service
from djl_python.properties_manager.vllm_rb_properties import VllmRbProperties


def _initialize(properties):
    """Runs VLLMHandler.initialize against mocked vLLM serving classes."""
    handler = service.VLLMHandler()
    names = ("AsyncLLMEngine", "OpenAIServingModels", "OpenAIServingRender",
             "OpenAIServingCompletion", "OpenAIServingChat", "SessionManager")
    with tempfile.TemporaryDirectory() as model_dir, \
            ExitStack() as stack:
        properties = {
            "engine": "Python",
            "model_id": "some_model",
            "model_dir": model_dir,
            **properties
        }
        mocks = {
            name: stack.enter_context(patch.object(service, name))
            for name in names
        }
        stack.enter_context(
            patch.object(service, "load_chat_template", return_value=None))
        stack.enter_context(
            patch.object(VllmRbProperties,
                         "get_engine_args",
                         return_value=MagicMock(served_model_name=None,
                                                model="some_model")))
        asyncio.run(handler.initialize(properties))
    return handler, mocks


class Killed(Exception):
    """Stands in for the end of the process that kill_process_tree causes."""


class TestEngineWatch(unittest.TestCase):

    def _watch(self, check_health, timeout):
        handler = service.VLLMHandler()
        handler.vllm_engine = MagicMock(check_health=check_health)
        with patch.object(service, "ENGINE_HEALTH_CHECK_INTERVAL_SECONDS", 0.01), \
                patch.object(service, "kill_process_tree",
                             side_effect=Killed) as kill:
            try:
                asyncio.run(
                    asyncio.wait_for(handler.watch_engine(), timeout=timeout))
            finally:
                self.kill = kill

    def test_an_engine_that_dies_while_no_request_runs_ends_the_process(self):
        check_health = AsyncMock(
            side_effect=[None, None,
                         RuntimeError("engine core died")])
        with self.assertRaises(Killed):
            self._watch(check_health, timeout=10)

        self.kill.assert_called_once_with(os.getpid())
        self.assertEqual(3, check_health.await_count)

    def test_a_running_engine_is_left_running(self):
        check_health = AsyncMock(return_value=None)
        with self.assertRaises(asyncio.TimeoutError):
            self._watch(check_health, timeout=0.5)

        self.kill.assert_not_called()
        self.assertGreater(check_health.await_count, 1)

    def test_initialize_starts_watching_the_engine(self):
        with patch.object(service.VLLMHandler, "watch_engine",
                          AsyncMock()) as watch:
            handler, _ = _initialize({})

        watch.assert_called_once_with()
        self.assertIsInstance(handler.engine_watch, asyncio.Task)


if __name__ == '__main__':
    unittest.main()
