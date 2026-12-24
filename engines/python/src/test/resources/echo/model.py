#!/usr/bin/env python
#
# Copyright 2021 Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"). You may not use this file
# except in compliance with the License. A copy of the License is located at
#
# http://aws.amazon.com/apache2.0/
#
# or in the "LICENSE.txt" file accompanying this file. This file is distributed on an "AS IS"
# BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, express or implied. See the License for
# the specific language governing permissions and limitations under the License.
"""
Test Python model example.
"""

import logging
import os
import subprocess
import sys
import threading
import time
from concurrent.futures.process import BrokenProcessPool

from djl_python import Input
from djl_python import Output

# a start waits while the test holds this file, before the engine listens
START_BARRIER = os.environ.get("ECHO_START_BARRIER")
while START_BARRIER and os.path.exists(START_BARRIER):
    time.sleep(0.05)


def stream_token():
    for i in range(5):
        time.sleep(1)
        yield f"t-{i}\n"


def handle(inputs: Input):
    """
    Default handler function
    """
    barrier = inputs.get_property("restart_barrier")
    if barrier and inputs.is_empty():
        # initialization waits while the test holds the barrier file
        while os.path.exists(barrier):
            time.sleep(0.05)
    fail_init = inputs.get_property("fail_init")
    if fail_init and inputs.is_empty() and os.path.exists(fail_init):
        # initialization crashes while the test holds this file, and only
        # once if the file says so
        with open(fail_init) as f:
            once = f.read().strip() == "once"
        if once:
            os.remove(fail_init)
        sys.exit(1)
    close_output = inputs.get_property("close_output")
    if close_output and inputs.is_empty() and os.path.exists(close_output):
        # initialization ends the output of the process a second before it
        # answers, once: the model server then sees a process that ends just
        # after its model loaded
        os.remove(close_output)
        sys.stdout.flush()
        sys.stderr.flush()
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, 1)
        os.dup2(devnull, 2)
        time.sleep(1)
    output_holder = inputs.get_property("output_holder")
    if output_holder and inputs.is_empty() and os.path.exists(output_holder):
        # initialization starts, once, a process that shares the output of
        # this process and outlives it, as a process a model starts can, and
        # leaves its pid in the file's name + ".pid"
        sleep = "import time; time.sleep(600)"
        args = [sys.executable, "-c", sleep, output_holder]
        holder = subprocess.Popen(args, stdout=1, stderr=2)
        with open(output_holder, "w") as f:
            f.write(str(holder.pid))
        os.replace(output_holder, output_holder + ".pid")
    exit_after_load = inputs.get_property("exit_after_load")
    if exit_after_load and inputs.is_empty() and os.path.exists(
            exit_after_load):
        # while the test holds this file, every process exits 0.2 s after
        # its initialization, which answers first
        threading.Timer(0.2, os._exit, args=(7, )).start()
    if inputs.contains_key("wait"):
        # the request waits while the test holds this file, and leaves the
        # file's name + ".waiting" once it waits
        wait = inputs.get_as_string("wait")
        with open(wait + ".waiting", "w"):
            pass
        while os.path.exists(wait):
            time.sleep(0.05)
    if inputs.contains_key("exception"):
        ex = inputs.get_as_string("exception")
        raise ValueError(ex)
    elif inputs.contains_key("typeerror"):
        return "invalid_type"
    elif inputs.contains_key("keyerror"):
        raise KeyError(inputs.get_as_string("keyerror"))
    elif inputs.contains_key("typeerror_raise"):
        raise TypeError(inputs.get_as_string("typeerror_raise"))
    elif inputs.contains_key("broken_pool"):
        raise BrokenProcessPool(inputs.get_as_string("broken_pool"))
    elif inputs.contains_key("exit"):
        sys.exit()
    elif inputs.contains_key("OOM"):
        raise MemoryError

    data = inputs.get_as_bytes()

    outputs = Output()
    content_type = inputs.get_property("content-type")
    if content_type:
        outputs.add_property("content-type", content_type)

    if inputs.is_batch():
        logging.info(f"Dynamic batching size: {inputs.get_batch_size()}.")
        batch = inputs.get_batches()
        for i, item in enumerate(batch):
            outputs.add(item.get_as_bytes(), key="data", batch_index=i)
    else:
        if inputs.contains_key("stream"):
            outputs.add_stream_content(stream_token(), None)
        else:
            outputs.add(data, key="data")

    return outputs
