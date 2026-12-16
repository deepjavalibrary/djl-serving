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
"""
Request ``parameters`` must not be able to change model loading options.

Which code may run is chosen by the operator in serving.properties, not per
request. ``custom_generate``, keys starting with an underscore and keys that
choose where model code is fetched from are never taken from a request. A
request's ``trust_remote_code`` is honored only when the model was deployed
with ``option.trust_remote_code=true`` and Secure Mode is off. These tests build a tiny local model, so they need no network and no
GPU, and drive the real ``djl_python.huggingface`` handler.

A request that names these keys may either be rejected with an error or be
served with the keys removed. What must never happen is that the keys reach
``model.generate`` or that the named ``custom_generate/generate.py`` runs.
"""

import copy
import logging
import os
import shutil
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
import transformers
from transformers import GPT2Config, GPT2LMHeadModel, GenerationMixin
from transformers import PreTrainedTokenizerFast

from djl_python import Input, huggingface, input_parser
from djl_python.request_io import TextInput
from djl_python.test_model import TestHandler, create_json_request

TMP_ROOT = tempfile.mkdtemp(prefix="djl_req_params_")

SERVER_ONLY_KEYS = ("trust_remote_code", "custom_generate")

# Keys starting with an underscore are internal and never taken from a request.
INTERNAL_KEYS = ("_from_model_config", "_internal", "__dunder")

# Where model code is fetched from is decided when the model is deployed.
FETCH_OPTION_KEYS = ("cache_dir", "force_download", "local_files_only",
                     "proxies", "repo_type", "revision", "subfolder", "token",
                     "tqdm_class", "user_agent")

GENERATE_PY = '''
import os


def generate(model, input_ids=None, **kwargs):
    path = os.environ.get("DJL_TEST_MARKER_FILE")
    if path:
        with open(path, "w") as f:
            f.write(str(os.getpid()))
    return input_ids
'''


def _build_tiny_model(model_dir: str):
    vocab = {"[UNK]": 0, "[PAD]": 1, "[EOS]": 2}
    for w in ("hello", "world", "a", "b", "c", "user", "assistant", "hi"):
        vocab[w] = len(vocab)
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok,
                                   unk_token="[UNK]",
                                   pad_token="[PAD]",
                                   eos_token="[EOS]")
    fast.chat_template = ("{% for m in messages %}{{ m['content'] }} "
                          "{% endfor %}")
    fast.save_pretrained(model_dir)
    torch.manual_seed(0)
    config = GPT2Config(vocab_size=len(vocab),
                        n_positions=64,
                        n_embd=16,
                        n_layer=1,
                        n_head=2,
                        pad_token_id=1,
                        eos_token_id=2,
                        bos_token_id=2)
    GPT2LMHeadModel(config).save_pretrained(model_dir)


def _build_generate_repo(repo_dir: str):
    os.makedirs(os.path.join(repo_dir, "custom_generate"), exist_ok=True)
    with open(os.path.join(repo_dir, "custom_generate", "generate.py"),
              "w") as f:
        f.write(GENERATE_PY)


def _write_properties(model_dir: str, props: dict):
    with open(os.path.join(model_dir, "serving.properties"), "w") as f:
        f.write("engine=Python\n")
        for k, v in props.items():
            f.write(f"option.{k}={v}\n")


def _join_worker_threads(timeout=60):
    for t in threading.enumerate():
        if t is not threading.current_thread() and not t.daemon:
            t.join(timeout)


class _GenerateRecorder:
    """Wraps model.generate and records the keyword arguments it receives."""

    def __init__(self, model):
        self.calls = []
        self._orig = model.generate
        model.generate = self

    def __call__(self, *args, **kwargs):
        self.calls.append(dict(kwargs))
        return self._orig(*args, **kwargs)


class _LogCapture(logging.Handler):

    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def _contains_key(obj, key):
    if isinstance(obj, dict):
        return any(k == key or _contains_key(v, key) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return any(_contains_key(v, key) for v in obj)
    return False


class TestHuggingFaceRequestParameters(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.model_dir = os.path.join(TMP_ROOT, "model")
        cls.repo_dir = os.path.join(TMP_ROOT, "generate_repo")
        os.makedirs(cls.model_dir, exist_ok=True)
        _build_tiny_model(cls.model_dir)
        _build_generate_repo(cls.repo_dir)
        cls.marker = os.path.join(TMP_ROOT, "marker.txt")
        cls._prev_marker_env = os.environ.get("DJL_TEST_MARKER_FILE")
        os.environ["DJL_TEST_MARKER_FILE"] = cls.marker

    @classmethod
    def tearDownClass(cls):
        if cls._prev_marker_env is None:
            os.environ.pop("DJL_TEST_MARKER_FILE", None)
        else:
            os.environ["DJL_TEST_MARKER_FILE"] = cls._prev_marker_env
        shutil.rmtree(TMP_ROOT, ignore_errors=True)

    def setUp(self):
        if os.path.exists(self.marker):
            os.remove(self.marker)
        # The handler tests choose Secure Mode themselves.
        self._secure_mode = os.environ.pop("SAGEMAKER_SECURE_MODE", None)

    def tearDown(self):
        os.environ.pop("SAGEMAKER_SECURE_MODE", None)
        if self._secure_mode is not None:
            os.environ["SAGEMAKER_SECURE_MODE"] = self._secure_mode

    # ---------------------------------------------------------------- helpers
    def _handler(self, **extra_props):
        props = {
            "model_id": self.model_dir,
            "task": "text-generation",
            "rolling_batch": "disable",
            "device_map": "cpu",
        }
        props.update(extra_props)
        _write_properties(self.model_dir, props)
        cwd = os.getcwd()
        try:
            handler = TestHandler(huggingface, self.model_dir)
            # initialization request
            handler.inference(Input())
        finally:
            os.chdir(cwd)
        service = huggingface._service
        model = service.model if service.model is not None else (
            service.hf_pipeline_unwrapped.model)
        recorder = _GenerateRecorder(model)
        return handler, service, recorder

    @staticmethod
    def _capture_pipeline(service):
        """Replaces the pipeline and returns the kwargs of each call."""
        seen = []

        def fake_pipeline(inputs, **kwargs):
            seen.append(kwargs)
            return [{"generated_text": "x"} for _ in inputs]

        service.hf_pipeline = fake_pipeline
        return seen

    def _send(self, handler, body):
        # Rejecting the request is an acceptable outcome, so an error raised
        # by the handler is recorded rather than failing the test. The
        # assertions then check what reached generate() and what ran.
        try:
            out = handler.inference(create_json_request(body))
        except Exception as e:  # pylint: disable=broad-except
            out = e
        finally:
            _join_worker_threads()
        return out

    def _assert_not_forwarded(self, recorder, label):
        self.assertTrue(recorder.calls,
                        f"{label}: model.generate was not called")
        ran = os.path.exists(self.marker)
        self.assertFalse(ran,
                         f"{label}: custom_generate/generate.py was executed")
        for call in recorder.calls:
            for key in SERVER_ONLY_KEYS:
                self.assertFalse(
                    _contains_key(call, key),
                    f"{label}: request key '{key}' reached model.generate: "
                    f"{sorted(call)}")

    # ----------------------------------------------------------------- both keys
    def test_both_keys(self):
        handler, _, recorder = self._handler()
        self._send(
            handler, {
                "inputs": "hello",
                "parameters": {
                    "max_new_tokens": 4,
                    "custom_generate": self.repo_dir,
                    "trust_remote_code": True,
                }
            })
        self._assert_not_forwarded(recorder, "both keys")

    def test_both_keys_operator_option_false(self):
        handler, _, recorder = self._handler(trust_remote_code="false")
        self._send(
            handler, {
                "inputs": "hello",
                "parameters": {
                    "max_new_tokens": 4,
                    "custom_generate": self.repo_dir,
                    "trust_remote_code": True,
                }
            })
        self._assert_not_forwarded(recorder, "operator option false")

    # -------------------------------------------------------------- variants
    def test_trust_flag_alone(self):
        # Without custom_generate, the flag still lets the request opt into
        # generation modes that transformers loads from a Hub repository.
        handler, _, recorder = self._handler()
        self._send(
            handler, {
                "inputs": "hello",
                "parameters": {
                    "max_new_tokens": 2,
                    "trust_remote_code": True,
                }
            })
        self._assert_not_forwarded(recorder, "trust flag alone")

    def test_custom_generate_alone(self):
        handler, _, recorder = self._handler()
        self._send(
            handler, {
                "inputs": "hello",
                "parameters": {
                    "max_new_tokens": 2,
                    "custom_generate": self.repo_dir,
                }
            })
        self._assert_not_forwarded(recorder, "custom_generate alone")

    def test_string_true_value(self):
        handler, _, recorder = self._handler()
        self._send(
            handler, {
                "inputs": "hello",
                "parameters": {
                    "max_new_tokens": 2,
                    "custom_generate": self.repo_dir,
                    "trust_remote_code": "true",
                }
            })
        self._assert_not_forwarded(recorder, "string true")

    def test_batched_inputs(self):
        handler, _, recorder = self._handler()
        self._send(
            handler, {
                "inputs": ["hello", "world"],
                "parameters": {
                    "max_new_tokens": 2,
                    "custom_generate": self.repo_dir,
                    "trust_remote_code": True,
                }
            })
        self._assert_not_forwarded(recorder, "batched inputs")

    def test_streaming_huggingface_streamer(self):
        handler, _, recorder = self._handler(enable_streaming="huggingface")
        self._send(
            handler, {
                "inputs": "hello",
                "parameters": {
                    "max_new_tokens": 2,
                    "custom_generate": self.repo_dir,
                    "trust_remote_code": True,
                }
            })
        self._assert_not_forwarded(recorder, "streaming")

    def test_operator_option_true_still_not_per_request(self):
        # Even when the operator trusts the model's own code, the request must
        # not be able to choose a different repository to run.
        handler, _, recorder = self._handler(trust_remote_code="true")
        self._send(
            handler, {
                "inputs": "hello",
                "parameters": {
                    "max_new_tokens": 2,
                    "custom_generate": self.repo_dir,
                    "trust_remote_code": True,
                }
            })
        # Under either policy (drop both keys always, or honor the flag only
        # when the operator enabled it) the request must not pick the code.
        self.assertTrue(recorder.calls, "model.generate was not called")
        self.assertFalse(os.path.exists(self.marker),
                         "operator option true: generate.py was executed")
        for call in recorder.calls:
            self.assertFalse(
                _contains_key(call, "custom_generate"),
                f"operator option true: custom_generate reached generate: "
                f"{sorted(call)}")

    def test_flag_honored_when_operator_enabled(self):
        # With option.trust_remote_code=true the per-request flag still reaches
        # generate(), so decoding modes that transformers loads from its own
        # Hub repositories (contrastive search, group beam search, ...) work.
        handler, _, recorder = self._handler(trust_remote_code="true")
        self._send(
            handler, {
                "inputs": "hello",
                "parameters": {
                    "max_new_tokens": 2,
                    "trust_remote_code": True,
                }
            })
        self.assertTrue(recorder.calls, "model.generate was not called")
        self.assertIs(True, recorder.calls[-1].get("trust_remote_code"))

    def test_nested_generate_kwargs_on_pipeline_tasks(self):
        # For tasks other than text-generation the handler calls the
        # transformers pipeline directly. Pipelines such as
        # automatic-speech-recognition merge a nested "generate_kwargs" dict
        # into the generate() call, so the keys must not get through nested.
        handler, service, _ = self._handler()
        seen = []

        def fake_pipeline(inputs, **kwargs):
            seen.append(kwargs)
            return [{"generated_text": "x"} for _ in inputs]

        service.hf_pipeline = fake_pipeline
        self._send(
            handler, {
                "inputs": "hello",
                "parameters": {
                    "generate_kwargs": {
                        "custom_generate": self.repo_dir,
                        "trust_remote_code": True,
                    }
                }
            })
        self.assertTrue(seen, "pipeline was not called")
        for kwargs in seen:
            for key in SERVER_ONLY_KEYS:
                self.assertFalse(
                    _contains_key(kwargs, key),
                    f"nested: '{key}' reached the pipeline: {kwargs}")

    def test_flag_removed_in_secure_mode(self):
        # Secure Mode decides which code may run; the request flag never
        # reaches generate() there, even if the deployment enabled it.
        handler, _, recorder = self._handler(trust_remote_code="true")
        prev = os.environ.get("SAGEMAKER_SECURE_MODE")
        os.environ["SAGEMAKER_SECURE_MODE"] = "True"
        try:
            self._send(
                handler, {
                    "inputs": "hello",
                    "parameters": {
                        "max_new_tokens": 2,
                        "trust_remote_code": True,
                    }
                })
        finally:
            if prev is None:
                os.environ.pop("SAGEMAKER_SECURE_MODE", None)
            else:
                os.environ["SAGEMAKER_SECURE_MODE"] = prev
        self.assertTrue(recorder.calls, "model.generate was not called")
        self._assert_not_forwarded(recorder, "secure mode")

    def test_nested_forward_params_on_pipeline_tasks(self):
        # The text-to-audio pipeline also merges a nested "forward_params"
        # dict into the generate() call.
        handler, service, _ = self._handler()
        seen = self._capture_pipeline(service)
        self._send(
            handler, {
                "inputs": "hello",
                "parameters": {
                    "forward_params": {
                        "custom_generate": self.repo_dir,
                        "trust_remote_code": True,
                        "do_sample": False,
                    }
                }
            })
        self.assertTrue(seen, "pipeline was not called")
        self.assertEqual({"do_sample": False}, seen[-1].get("forward_params"))

    def test_other_nested_values_are_unchanged(self):
        # Only the top level and the dicts that pipelines pass on to
        # generate() are checked. Values nested anywhere else, such as the
        # JSON schema of a tool, can use the same names for their own fields.
        handler, service, _ = self._handler()
        seen = self._capture_pipeline(service)
        names = SERVER_ONLY_KEYS + INTERNAL_KEYS + FETCH_OPTION_KEYS
        properties = {k: {"type": "string"} for k in names}
        tools = [{
            "type": "function",
            "function": {
                "name": "lookup",
                "parameters": {
                    "type": "object",
                    "properties": properties
                },
            },
        }]
        options = [{k: "x" for k in names}]
        self._send(
            handler, {
                "inputs": "hello",
                "parameters": {
                    "tools": copy.deepcopy(tools),
                    "options": copy.deepcopy(options),
                }
            })
        self.assertTrue(seen, "pipeline was not called")
        self.assertEqual(tools, seen[-1].get("tools"))
        self.assertEqual(options, seen[-1].get("options"))

    def test_guard_list_nested_keys_do_not_run_code(self):
        # Keys inside a list never become generate() arguments, so leaving
        # them in place does not let a request pick code to run.
        handler, _, recorder = self._handler()
        options = [{
            "custom_generate": self.repo_dir,
            "trust_remote_code": True
        }]
        self._send(
            handler, {
                "inputs": "hello",
                "parameters": {
                    "max_new_tokens": 2,
                    "options": options
                }
            })
        self.assertTrue(recorder.calls, "model.generate was not called")
        self.assertFalse(os.path.exists(self.marker),
                         "list-nested keys executed generate.py")
        for call in recorder.calls:
            for key in SERVER_ONLY_KEYS:
                self.assertNotIn(key, call,
                                 f"'{key}' became a generate() argument")

    def test_nested_flag_kept_when_operator_enabled(self):
        handler, service, _ = self._handler(trust_remote_code="true")
        seen = []

        def fake_pipeline(inputs, **kwargs):
            seen.append(kwargs)
            return [{"generated_text": "x"} for _ in inputs]

        service.hf_pipeline = fake_pipeline
        self._send(
            handler, {
                "inputs": "hello",
                "parameters": {
                    "generate_kwargs": {
                        "custom_generate": self.repo_dir,
                        "trust_remote_code": True,
                    }
                }
            })
        self.assertTrue(seen, "pipeline was not called")
        self.assertEqual({"trust_remote_code": True},
                         seen[-1].get("generate_kwargs"))

    # ------------------------------------------------- normal requests still work
    def test_ordinary_parameters_still_forwarded(self):
        handler, _, recorder = self._handler()
        capture = _LogCapture()
        logging.getLogger().addHandler(capture)
        try:
            out = self._send(
                handler, {
                    "inputs": "hello",
                    "parameters": {
                        "max_new_tokens": 3,
                        "do_sample": False,
                    }
                })
        finally:
            logging.getLogger().removeHandler(capture)
        self.assertNotIsInstance(out, Exception, f"request failed: {out}")
        self.assertFalse(
            [m for m in capture.messages if m.startswith("Ignoring ")],
            capture.messages)
        self.assertTrue(recorder.calls, "model.generate was not called")
        self.assertEqual(3, recorder.calls[-1].get("max_new_tokens"))
        self.assertIs(False, recorder.calls[-1].get("do_sample"))

    # ----------------------- paths that already ignore these keys on master
    def test_guard_chat_completions_drops_unknown_fields(self):
        handler, _, recorder = self._handler()
        self._send(
            handler, {
                "messages": [{
                    "role": "user",
                    "content": "hi"
                }],
                "max_tokens": 2,
                "custom_generate": self.repo_dir,
                "trust_remote_code": True,
            })
        self._assert_not_forwarded(recorder, "chat completions")

    def test_guard_key_spelling_variants_are_not_honored(self):
        # transformers reads the exact lowercase names. Other spellings are not
        # honored by generate(); this pins that they do not run either.
        handler, _, recorder = self._handler()
        for variant in ({
                "Custom_Generate": self.repo_dir,
                "TRUST_REMOTE_CODE": True
        }, {
                "custom-generate": self.repo_dir,
                "trust-remote-code": True
        }):
            body = {"inputs": "hello", "parameters": {"max_new_tokens": 2}}
            body["parameters"].update(variant)
            self._send(handler, body)
        self.assertTrue(recorder.calls, "model.generate was not called")
        self.assertFalse(os.path.exists(self.marker),
                         "spelling variant executed generate.py")

    # ------------------------------ keys starting with an underscore
    def test_internal_keys_removed_when_flag_kept(self):
        # Keys starting with an underscore are internal, so they must not get
        # through even when the request flag is honored.
        keys = INTERNAL_KEYS
        handler, _, recorder = self._handler(trust_remote_code="true")
        params = {"max_new_tokens": 2, "trust_remote_code": True}
        params.update({k: "x" for k in keys})
        self._send(handler, {"inputs": "hello", "parameters": params})
        self.assertTrue(recorder.calls, "model.generate was not called")
        for call in recorder.calls:
            for key in keys:
                self.assertNotIn(key, call, f"'{key}' reached model.generate")
            self.assertIs(True, call.get("trust_remote_code"))

    def test_internal_keys_removed_when_nested(self):
        handler, service, _ = self._handler(trust_remote_code="true")
        seen = []

        def fake_pipeline(inputs, **kwargs):
            seen.append(kwargs)
            return [{"generated_text": "x"} for _ in inputs]

        service.hf_pipeline = fake_pipeline
        nested = {k: "x" for k in INTERNAL_KEYS}
        nested["trust_remote_code"] = True
        nested["max_new_tokens"] = 2
        self._send(
            handler, {
                "inputs": "hello",
                "parameters": {
                    "generate_kwargs": nested,
                    "options": [{
                        "_internal": "x"
                    }],
                }
            })
        self.assertTrue(seen, "pipeline was not called")
        self.assertEqual({
            "trust_remote_code": True,
            "max_new_tokens": 2
        }, seen[-1].get("generate_kwargs"))
        # Not a generate() argument, so it is left as it is.
        self.assertEqual([{"_internal": "x"}], seen[-1].get("options"))

    # ------------------- keys that choose where model code is fetched from
    def test_fetch_options_removed_from_generate_arguments(self):
        handler, service, _ = self._handler(trust_remote_code="true")
        seen = self._capture_pipeline(service)
        params = {k: "x" for k in FETCH_OPTION_KEYS}
        params["generate_kwargs"] = {k: "x" for k in FETCH_OPTION_KEYS}
        params["generate_kwargs"]["max_new_tokens"] = 2
        params["forward_params"] = {k: "x" for k in FETCH_OPTION_KEYS}
        params["forward_params"]["do_sample"] = False
        params["options"] = [{k: "x" for k in FETCH_OPTION_KEYS}]
        self._send(handler, {"inputs": "hello", "parameters": params})
        self.assertTrue(seen, "pipeline was not called")
        self.assertEqual({"max_new_tokens": 2},
                         seen[-1].get("generate_kwargs"))
        self.assertEqual({"do_sample": False}, seen[-1].get("forward_params"))
        # Not a generate() argument, so it is left as it is.
        options = [{k: "x" for k in FETCH_OPTION_KEYS}]
        self.assertEqual(options, seen[-1].get("options"))
        for key in FETCH_OPTION_KEYS:
            self.assertNotIn(key, seen[-1])


class TestParseTextInputsParams(unittest.TestCase):
    """The removal runs for every request schema, not only the default one."""

    def test_rolling_batch_branch(self):
        request_input = TextInput()
        configs = SimpleNamespace(bedrock_compat=False,
                                  trust_remote_code=False)
        input_map = {
            "inputs": "hello",
            "parameters": {
                "max_new_tokens": 2,
                "custom_generate": "x",
                "trust_remote_code": True,
                "_internal": "x",
                "revision": "x",
                "generate_kwargs": {
                    "token": "x"
                },
            }
        }
        input_parser.parse_text_inputs_params(request_input,
                                              Input(),
                                              input_map,
                                              configs=configs,
                                              is_rolling_batch=True)
        self.assertEqual(
            {
                "max_new_tokens": 2,
                "stream": False,
                "generate_kwargs": {}
            }, request_input.parameters)


class TestRemoveLoadingOptionsScope(unittest.TestCase):
    """Keys are removed at the top level and inside the dicts that pipelines
    pass on to generate(), and nowhere else."""

    def _run(self, params, operator_flag=False):
        env = dict(os.environ)
        env.pop("SAGEMAKER_SECURE_MODE", None)
        configs = SimpleNamespace(trust_remote_code=operator_flag)
        with mock.patch.dict(os.environ, env, clear=True):
            input_parser._remove_loading_options(params, configs)

    def test_generate_argument_dicts_are_cleaned(self):
        for name in ("generate_kwargs", "forward_params"):
            params = {
                name: {
                    "custom_generate": "x",
                    "trust_remote_code": True,
                    "_a": 1,
                    "token": "x",
                    "top_k": 1,
                }
            }
            self._run(params)
            self.assertEqual({name: {"top_k": 1}}, params, name)

    def test_values_nested_deeper_are_unchanged(self):
        inner = {"custom_generate": "x", "_a": 1, "token": "x"}
        params = {
            "generate_kwargs": {
                "extra": dict(inner)
            },
            "forward_params": {
                "extra": [dict(inner)]
            },
            "options": [dict(inner)],
            "other": dict(inner),
        }
        expected = copy.deepcopy(params)
        self._run(params)
        self.assertEqual(expected, params)

    def test_non_dict_generate_arguments_are_left_alone(self):
        params = {
            "generate_kwargs": [{
                "custom_generate": "x"
            }],
            "forward_params": "x",
        }
        expected = copy.deepcopy(params)
        self._run(params)
        self.assertEqual(expected, params)

    def test_sub_model_prefixes(self):
        # These models' generate() pass "<prefix>_<name>" on to a sub-model's
        # generate() as "<name>".
        for prefix in ("text_", "speech_", "semantic_", "coarse_", "fine_",
                       "thinker_", "talker_", "token2wav_", "depth_decoder_"):
            params = {
                f"{prefix}custom_generate": "x",
                f"{prefix}trust_remote_code": True,
                f"{prefix}revision": "x",
                f"{prefix}token": "x",
                f"{prefix}_commit_hash": "x",
                f"{prefix}max_new_tokens": 2,
            }
            self._run(params)
            self.assertEqual({f"{prefix}max_new_tokens": 2}, params, prefix)

    def test_code_keys_count_with_any_prefix(self):
        params = {
            "other_custom_generate": "x",
            "a_b_trust_remote_code": True,
            "other_revision": "x",
            "ignore_eos_token": True,
            "max_new_tokens": 2,
        }
        self._run(params)
        self.assertEqual(
            {
                "other_revision": "x",
                "ignore_eos_token": True,
                "max_new_tokens": 2
            }, params)

    def test_prefixed_flag_kept_when_operator_enabled(self):
        params = {
            "text_trust_remote_code": True,
            "text_custom_generate": "x",
            "text_revision": "x",
            "_trust_remote_code": True,
        }
        self._run(params, operator_flag=True)
        self.assertEqual({"text_trust_remote_code": True}, params)

    def test_older_fetch_option_names(self):
        params = {"use_auth_token": "x", "resume_download": True, "top_k": 1}
        self._run(params)
        self.assertEqual({"top_k": 1}, params)

    def test_non_dict_parameters_are_left_alone(self):
        for value in (None, "text", [{"custom_generate": "x"}]):
            expected = copy.deepcopy(value)
            with self.assertNoLogs(level="WARNING"):
                self._run(value)
            self.assertEqual(expected, value)


class TestSecureModeReading(unittest.TestCase):
    """Only "true", in any case, turns Secure Mode on, as on the server."""

    def _enabled(self, value):
        env = dict(os.environ)
        env.pop("SAGEMAKER_SECURE_MODE", None)
        if value is not None:
            env["SAGEMAKER_SECURE_MODE"] = value
        with mock.patch.dict(os.environ, env, clear=True):
            return input_parser._secure_mode_enabled()

    def test_on_values(self):
        for value in ("true", "TRUE", "True", "tRuE"):
            self.assertTrue(self._enabled(value), repr(value))

    def test_off_values(self):
        for value in (None, "", "false", "False", "1", "yes", "on", " true",
                      "true ", "truee"):
            self.assertFalse(self._enabled(value), repr(value))


class TestRemoveLoadingOptionsWarnings(unittest.TestCase):
    """One warning per request; it pins the text of each reason, the count,
    the limits on key names, and that values are never logged."""

    VALUE = "value-that-must-not-be-logged"

    def _run(self, params, operator_flag, secure_mode=None):
        env = dict(os.environ)
        env.pop("SAGEMAKER_SECURE_MODE", None)
        if secure_mode is not None:
            env["SAGEMAKER_SECURE_MODE"] = secure_mode
        configs = SimpleNamespace(trust_remote_code=operator_flag)
        with mock.patch.dict(os.environ, env, clear=True):
            with self.assertLogs(level="WARNING") as logs:
                input_parser._remove_loading_options(params, configs)
        self.assertEqual(1, len(logs.output), logs.output)
        self.assertNotIn(self.VALUE, logs.output[0])
        return logs.output[0]

    def test_flag_without_operator_option_names_the_option(self):
        params = {"trust_remote_code": self.VALUE, "top_k": 1}
        out = self._run(params, operator_flag=False)
        self.assertEqual({"top_k": 1}, params)
        self.assertIn("Ignoring 1 request parameter(s) ('trust_remote_code')",
                      out)
        self.assertIn(
            "set option.trust_remote_code=true when deploying the model "
            "to allow trust_remote_code", out)

    def test_flag_in_secure_mode_says_secure_mode(self):
        params = {"trust_remote_code": self.VALUE}
        out = self._run(params, operator_flag=True, secure_mode="TRUE")
        self.assertEqual({}, params)
        self.assertIn("trust_remote_code is not allowed in Secure Mode", out)
        self.assertNotIn("option.trust_remote_code", out)
        # Secure Mode is named even when the option is also off.
        out = self._run({"trust_remote_code": self.VALUE},
                        operator_flag=False,
                        secure_mode="true")
        self.assertIn("trust_remote_code is not allowed in Secure Mode", out)

    def test_flag_kept_logs_nothing_for_it(self):
        params = {"trust_remote_code": True, "custom_generate": self.VALUE}
        out = self._run(params, operator_flag=True)
        self.assertEqual({"trust_remote_code": True}, params)
        self.assertIn("Ignoring 1 request parameter(s) ('custom_generate')",
                      out)
        self.assertIn(
            "custom_generate can only be set when the model is deployed", out)
        self.assertNotIn("trust_remote_code'", out)

    def test_non_string_keys_are_left_alone(self):
        params = {1: "a", "custom_generate": self.VALUE}
        self._run(params, operator_flag=False)
        self.assertEqual({1: "a"}, params)

    def test_internal_key_wording(self):
        params = {"generate_kwargs": {"_internal": self.VALUE}}
        out = self._run(params, operator_flag=True)
        self.assertEqual({"generate_kwargs": {}}, params)
        self.assertIn("('_internal')", out)
        self.assertIn("keys starting with an underscore are internal", out)

    def test_fetch_option_wording(self):
        params = {"revision": self.VALUE}
        out = self._run(params, operator_flag=True)
        self.assertEqual({}, params)
        self.assertIn("('revision')", out)
        self.assertIn(
            "where model code is fetched from is decided when the model is "
            "deployed", out)

    def test_none_value_is_removed_and_counted(self):
        params = {"custom_generate": None, "top_k": 1}
        out = self._run(params, operator_flag=False)
        self.assertEqual({"top_k": 1}, params)
        self.assertIn("Ignoring 1 request parameter(s)", out)

    def test_one_line_with_count_and_all_reasons(self):
        params = {
            "custom_generate": self.VALUE,
            "trust_remote_code": self.VALUE,
            "_a": self.VALUE,
            "token": self.VALUE,
        }
        out = self._run(params, operator_flag=False)
        self.assertEqual({}, params)
        self.assertIn(
            "Ignoring 4 request parameter(s) ('custom_generate', "
            "'trust_remote_code', '_a', 'token'): ", out)
        reasons = out.split("): ", 1)[1].split("; ")
        self.assertEqual(4, len(reasons), reasons)

    def test_repeated_reason_is_listed_once(self):
        params = {"_a": 1, "_b": 2, "_c": 3}
        out = self._run(params, operator_flag=False)
        self.assertEqual(
            1, out.count("keys starting with an underscore are internal"))

    def test_at_most_five_names(self):
        params = {f"_k{i}": self.VALUE for i in range(12)}
        out = self._run(params, operator_flag=False)
        self.assertEqual({}, params)
        self.assertIn("Ignoring 12 request parameter(s) ", out)
        for i in range(5):
            self.assertIn(f"'_k{i}'", out)
        for i in range(5, 12):
            self.assertNotIn(f"'_k{i}'", out)
        self.assertIn("and 7 more)", out)

    def test_exactly_five_names_has_no_more_suffix(self):
        params = {f"_k{i}": 1 for i in range(5)}
        out = self._run(params, operator_flag=False)
        self.assertIn("'_k4')", out)
        self.assertNotIn("more", out)

    def test_long_key_is_cut(self):
        key = "_" + "a" * 200
        out = self._run({key: self.VALUE}, operator_flag=False)
        self.assertIn(f"'{key[:64]}'", out)
        self.assertNotIn(key[:65], out)

    def test_unprintable_characters_are_replaced(self):
        out = self._run({"_a\nb\x1b": 1}, operator_flag=False)
        self.assertIn("'_a?b?'", out)
        self.assertNotIn("\n", out)


def _build_tiny_seamless_m4t():
    config = transformers.SeamlessM4TConfig(
        vocab_size=64,
        t2u_vocab_size=32,
        hidden_size=16,
        encoder_layers=1,
        decoder_layers=1,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=16,
        decoder_ffn_dim=16,
        speech_encoder_layers=1,
        speech_encoder_attention_heads=2,
        speech_encoder_intermediate_size=16,
        t2u_encoder_layers=1,
        t2u_decoder_layers=1,
        t2u_encoder_attention_heads=2,
        t2u_decoder_attention_heads=2,
        t2u_encoder_ffn_dim=16,
        t2u_decoder_ffn_dim=16,
        unit_hifi_gan_vocab_size=32,
        max_position_embeddings=64,
        t2u_max_position_embeddings=64,
        unit_embed_dim=16,
        lang_embed_dim=4,
        spkr_embed_dim=4,
        upsample_initial_channel=64,
        vocoder_num_langs=2,
        vocoder_num_spkrs=2,
        variance_predictor_kernel_size=3,
        var_pred_dropout=0.0)
    torch.manual_seed(0)
    model = transformers.SeamlessM4TForTextToSpeech(config).eval()
    model.generation_config.text_decoder_lang_to_code_id = {"eng": 3}
    model.generation_config.t2u_lang_code_to_id = {"eng": 0}
    model.generation_config.vocoder_lang_code_to_id = {"eng": 0}
    return model


class _Stop(Exception):
    pass


@unittest.skipUnless(hasattr(transformers, "SeamlessM4TForTextToSpeech"),
                     "needs SeamlessM4T")
class TestSubModelGenerate(unittest.TestCase):
    """SeamlessM4T's generate() passes "text_<name>" on to its text model's
    generate() as "<name>", so the prefixed keys must be removed too."""

    def test_prefixed_keys_do_not_reach_the_loader(self):
        model = _build_tiny_seamless_m4t()
        request = {
            "generate_kwargs": {
                "text_custom_generate": "some/repo",
                "text_trust_remote_code": True,
                "max_new_tokens": 2,
            }
        }
        calls = []

        def loader(self, name, trust_remote_code=None, **kwargs):
            calls.append((name, trust_remote_code))

            def custom_generate(**kwargs):
                raise _Stop()

            return custom_generate

        with mock.patch.object(GenerationMixin, "load_custom_generate",
                               loader):
            # The unfiltered keys do reach the loader, so this test checks
            # a path that exists in the installed transformers.
            with self.assertRaises(_Stop):
                model.generate(input_ids=torch.tensor([[5, 6, 7]]),
                               tgt_lang="eng",
                               **copy.deepcopy(request["generate_kwargs"]))
            self.assertEqual([("some/repo", True)], calls)
            calls.clear()

            env = dict(os.environ)
            env.pop("SAGEMAKER_SECURE_MODE", None)
            with mock.patch.dict(os.environ, env, clear=True):
                input_parser._remove_loading_options(
                    request, SimpleNamespace(trust_remote_code=False))
            self.assertEqual({"max_new_tokens": 2}, request["generate_kwargs"])
            try:
                model.generate(input_ids=torch.tensor([[5, 6, 7]]),
                               tgt_lang="eng",
                               **request["generate_kwargs"])
            except _Stop:
                self.fail("the loader ran for filtered parameters")
            except Exception:  # pylint: disable=broad-except
                # The tiny random model may fail later, in speech
                # generation. Only the loader matters here.
                pass
        self.assertEqual([], calls)


if __name__ == "__main__":
    unittest.main()
