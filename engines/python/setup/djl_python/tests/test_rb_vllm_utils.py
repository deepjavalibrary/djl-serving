import os
import sys
import unittest
from dataclasses import dataclass
from typing import List, Optional, Dict, Union
from collections import OrderedDict
from unittest import mock
from unittest.mock import Mock, MagicMock

from transformers import AutoTokenizer

import djl_python
from djl_python.output_formatter import _json_output_formatter
from djl_python.request import Request
from djl_python.request_io import TextGenerationOutput, TextInput, Sequence, Token
from djl_python.rolling_batch.rolling_batch_vllm_utils import update_multiple_sequences
'''These Mock classes are in compliance with vllm RequestOutput version 0.6.3.post1'''


@dataclass
class MockLogprob:
    logprob: float
    rank: Optional[int] = None
    decoded_token: Optional[str] = None


MockPromptLogprobs = List[Optional[Dict[int, MockLogprob]]]
MockSampleLogprobs = List[Dict[int, MockLogprob]]


class MockCompletionOutput:

    def __init__(
        self,
        index: int,
        text: str,
        token_ids: List[int],
        cumulative_logprob: float,
        logprobs: Optional[MockSampleLogprobs],
        finish_reason: Optional[str] = None,
        stop_reason: Union[int, str, None] = None,
    ) -> None:
        self.index = index
        self.text = text
        self.token_ids = token_ids
        self.cumulative_logprob = cumulative_logprob
        self.logprobs = logprobs
        self.finish_reason = finish_reason
        self.stop_reason = stop_reason

    def finished(self) -> bool:
        return self.finish_reason is not None


class MockRequestOutput:

    def __init__(
        self,
        request_id: str,
        prompt: str,
        prompt_token_ids: List[int],
        prompt_logprobs: Optional[MockPromptLogprobs],
        outputs: List[MockCompletionOutput],
        finished: bool,
        kv_transfer_params: Optional[Dict[str, Union[str, bool]]] = None,
    ) -> None:
        self.request_id = request_id
        self.prompt = prompt
        self.prompt_token_ids = prompt_token_ids
        self.prompt_logprobs = prompt_logprobs
        self.outputs = outputs
        self.finished = finished
        self.kv_transfer_params = kv_transfer_params


example_request_output = [
    MockRequestOutput(
        request_id="test_request_id",
        prompt="I am a",
        prompt_token_ids=[1, 315, 837, 264],
        prompt_logprobs=[
            None, {
                315: MockLogprob(logprob=-4.37, rank=8, decoded_token='I'),
                422: MockLogprob(logprob=-1.25, rank=1, decoded_token='#')
            }, {
                837: MockLogprob(logprob=-2.62, rank=3, decoded_token='am'),
            }, {
                264: MockLogprob(logprob=-1.73, rank=1, decoded_token='a')
            }
        ],
        outputs=[
            MockCompletionOutput(index=1,
                                 text=' member',
                                 token_ids=[4292],
                                 cumulative_logprob=-4.2740092277526855,
                                 logprobs=[{
                                     4292:
                                     MockLogprob(logprob=-4.2740092277526855,
                                                 rank=4,
                                                 decoded_token=' member'),
                                     2032:
                                     MockLogprob(logprob=-3.0240092277526855,
                                                 rank=1,
                                                 decoded_token=' big'),
                                     888:
                                     MockLogprob(logprob=-4.4099884033203125,
                                                 rank=3,
                                                 decoded_token=' new')
                                 }],
                                 finish_reason=None,
                                 stop_reason=None),
            MockCompletionOutput(index=0,
                                 text=' consolid',
                                 token_ids=[22968],
                                 cumulative_logprob=-12.117759704589844,
                                 logprobs=[{
                                     22968:
                                     MockLogprob(logprob=-12.117759704589844,
                                                 rank=5308,
                                                 decoded_token=' consolid'),
                                     2032:
                                     MockLogprob(logprob=-3.0240092277526855,
                                                 rank=1,
                                                 decoded_token=' big'),
                                     17372:
                                     MockLogprob(logprob=-13.409988403320312,
                                                 rank=10489,
                                                 decoded_token=' crown'),
                                     888:
                                     MockLogprob(logprob=-4.4099884033203125,
                                                 rank=3,
                                                 decoded_token=' new'),
                                 }],
                                 finish_reason=None,
                                 stop_reason=None)
        ],
        finished=False),
    MockRequestOutput(
        request_id="test_request_id",
        prompt="I am a",
        prompt_token_ids=[1, 315, 837, 264],
        prompt_logprobs=[
            None, {
                315: MockLogprob(logprob=-4.37, rank=8, decoded_token='I'),
                422: MockLogprob(logprob=-1.25, rank=1, decoded_token='#')
            }, {
                837: MockLogprob(logprob=-2.62, rank=3, decoded_token='am'),
            }, {
                264: MockLogprob(logprob=-1.73, rank=1, decoded_token='a')
            }
        ],
        outputs=[
            MockCompletionOutput(index=1,
                                 text=' of',
                                 token_ids=[302],
                                 cumulative_logprob=-4.3041129764169455,
                                 logprobs=[{
                                     302:
                                     MockLogprob(logprob=-0.03010374866425991,
                                                 rank=1,
                                                 decoded_token=' of'),
                                     235290:
                                     MockLogprob(logprob=-2.2026185989379883,
                                                 rank=1,
                                                 decoded_token='-'),
                                     578:
                                     MockLogprob(logprob=-2.2026185989379883,
                                                 rank=2,
                                                 decoded_token=' and')
                                 }],
                                 finish_reason=None,
                                 stop_reason=None),
            MockCompletionOutput(index=0,
                                 text='ated',
                                 token_ids=[601],
                                 cumulative_logprob=-13.402491569519043,
                                 logprobs=[{
                                     601:
                                     MockLogprob(logprob=-1.2847318649291992,
                                                 rank=2,
                                                 decoded_token='ated'),
                                     1028:
                                     MockLogprob(logprob=-0.909731924533844,
                                                 rank=1,
                                                 decoded_token='ator'),
                                     1162:
                                     MockLogprob(logprob=-0.8929234743118286,
                                                 rank=2,
                                                 decoded_token=' year')
                                 }],
                                 finish_reason=None,
                                 stop_reason=None)
        ],
        finished=False),
    MockRequestOutput(
        request_id="test_request_id",
        prompt="I am a",
        prompt_token_ids=[1, 315, 837, 264],
        prompt_logprobs=[
            None, {
                315: MockLogprob(logprob=-4.37, rank=8, decoded_token='I'),
                422: MockLogprob(logprob=-1.25, rank=1, decoded_token='#')
            }, {
                837: MockLogprob(logprob=-2.62, rank=3, decoded_token='am'),
            }, {
                264: MockLogprob(logprob=-1.73, rank=1, decoded_token='a')
            }
        ],
        outputs=[
            MockCompletionOutput(index=1,
                                 text=' the',
                                 token_ids=[272],
                                 cumulative_logprob=-4.815703457221389,
                                 logprobs=[{
                                     272:
                                     MockLogprob(logprob=-0.5115904808044434,
                                                 rank=1,
                                                 decoded_token=' the'),
                                     169181:
                                     MockLogprob(logprob=-8.463325500488281,
                                                 rank=196,
                                                 decoded_token=' aviator'),
                                     194366:
                                     MockLogprob(logprob=-2.463325023651123,
                                                 rank=1,
                                                 decoded_token=' Realtor')
                                 }],
                                 finish_reason='length',
                                 stop_reason=None),
            MockCompletionOutput(index=0,
                                 text=' or',
                                 token_ids=[442],
                                 cumulative_logprob=-20.4010648727417,
                                 logprobs=[{
                                     442:
                                     MockLogprob(logprob=-6.998573303222656,
                                                 rank=188,
                                                 decoded_token=' or'),
                                     28725:
                                     MockLogprob(logprob=-3.7798233032226562,
                                                 rank=1,
                                                 decoded_token=','),
                                     1622:
                                     MockLogprob(logprob=-4.463325023651123,
                                                 rank=2,
                                                 decoded_token=' New'),
                                     576:
                                     MockLogprob(logprob=-4.463325023651123,
                                                 rank=3,
                                                 decoded_token=' of')
                                 }],
                                 finish_reason='length',
                                 stop_reason=None)
        ],
        finished=True)
]

example_chunked_prefill_prompt_logprobs_request_output = [
    MockRequestOutput(request_id="test_chunked_request_id",
                      prompt="I am a",
                      prompt_token_ids=[1, 315, 837, 264],
                      prompt_logprobs=[
                          None, {
                              315:
                              MockLogprob(logprob=-4.37,
                                          rank=8,
                                          decoded_token='I'),
                              422:
                              MockLogprob(logprob=-1.25,
                                          rank=1,
                                          decoded_token='#')
                          }
                      ],
                      outputs=[
                          MockCompletionOutput(index=0,
                                               text='',
                                               token_ids=[],
                                               cumulative_logprob=0.0,
                                               logprobs=[],
                                               finish_reason=None,
                                               stop_reason=None)
                      ],
                      finished=False),
]

example_chunked_prefill_request_output = [
    MockRequestOutput(request_id="test_chunked_request_id",
                      prompt="I am a",
                      prompt_token_ids=[1, 315, 837, 264],
                      prompt_logprobs=None,
                      outputs=[
                          MockCompletionOutput(index=0,
                                               text='',
                                               token_ids=[],
                                               cumulative_logprob=0.0,
                                               logprobs=[],
                                               finish_reason=None,
                                               stop_reason=None)
                      ],
                      finished=False),
]

example_hidden_states_request_output = [
    MockRequestOutput(
        request_id="test_hidden_states_request_id",
        prompt="I am a",
        prompt_token_ids=[1, 315, 837, 264],
        prompt_logprobs=None,
        outputs=[
            MockCompletionOutput(index=0,
                                 text=' member',
                                 token_ids=[4292],
                                 cumulative_logprob=-4.2740092277526855,
                                 logprobs=None,
                                 finish_reason='length',
                                 stop_reason=None)
        ],
        finished=True,
        kv_transfer_params={
            "hidden_states_path": "/tmp/hidden_states/test.safetensors"
        },
    ),
]

example_no_hidden_states_request_output = [
    MockRequestOutput(request_id="test_no_hidden_states_request_id",
                      prompt="I am a",
                      prompt_token_ids=[1, 315, 837, 264],
                      prompt_logprobs=None,
                      outputs=[
                          MockCompletionOutput(
                              index=0,
                              text=' member',
                              token_ids=[4292],
                              cumulative_logprob=-4.2740092277526855,
                              logprobs=None,
                              finish_reason='length',
                              stop_reason=None)
                      ],
                      finished=True,
                      kv_transfer_params=None),
]


def _compare_tokens(expected_token, actual_token):
    return expected_token.id == actual_token.id and expected_token.text == actual_token.text and \
           expected_token.special_token == actual_token.special_token and \
           expected_token.log_prob == actual_token.log_prob


def _mock_vllm_module():
    """A `vllm` module stand-in whose `SamplingParams().__struct_fields__`
    mirrors the real msgspec.Struct fields translate_vllm_params relies on.
    Without this, SamplingParams is an unconfigured MagicMock and
    VLLM_GENERATION_PARAMS (computed from __struct_fields__ at import time)
    ends up empty, so filter_unused_generation_params silently strips every
    field - including extra_args - and the routing it's supposed to
    exercise is never actually tested."""
    sampling_params = MagicMock()
    sampling_params.__struct_fields__ = ("max_tokens", "temperature", "top_p",
                                         "n", "best_of", "stop", "seed",
                                         "logprobs", "prompt_logprobs",
                                         "ignore_eos", "use_beam_search",
                                         "output_kind", "extra_args")
    vllm_module = MagicMock()
    vllm_module.SamplingParams.return_value = sampling_params
    return vllm_module


class TestVllmUtils(unittest.TestCase):

    @mock.patch(
        'djl_python.rolling_batch.rolling_batch_vllm_utils.vLLMRequestOutput',
        new=MockRequestOutput)
    @mock.patch.dict(sys.modules, {'vllm': MagicMock()})
    @mock.patch.dict(sys.modules, {'vllm.inputs': MagicMock()})
    @mock.patch.dict(sys.modules, {'vllm.outputs': MagicMock()})
    @mock.patch.dict(sys.modules, {'vllm.lora.request': MagicMock()})
    def test_multiple_sequences(self):
        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        parameters = {
            "max_new_tokens": 3,
            "details": True,
            "decoder_input_details": True,
            "best_of": 2,
            "n": 2,
            "top_n_tokens": 3
        }
        server_parameters = parameters.copy()
        server_parameters.pop("details")

        request_input = TextInput(request_id=0,
                                  input_text="I am a",
                                  parameters=parameters.copy(),
                                  tokenizer=tokenizer)
        # 1. Creates the request
        req = Request(request_input)
        self.assertEqual(
            repr(
                TextGenerationOutput(
                    request_id=0,
                    input=TextInput(
                        request_id=0,
                        input_text="I am a",
                        parameters=parameters,
                        server_parameters=server_parameters,
                        output_formatter=_json_output_formatter,
                        tokenizer=tokenizer,
                    ),
                    sequences={},
                    finished=False)), repr(req.request_output))

        # 2. Creates the request cache
        mock_request_cache = OrderedDict(
            {"test_request_id": {
                "request_output": req.request_output
            }})

        # Test update_request_cache_with_output
        for vllm_request_output in example_request_output:
            djl_python.rolling_batch.rolling_batch_vllm_utils.update_request_cache_with_output(
                mock_request_cache, vllm_request_output, tokenizer)
        expected_sequences = {
            0:
            Sequence(tokens=[
                Token(id=22968,
                      text=' consolid',
                      log_prob=-12.117759704589844,
                      special_token=None),
                Token(id=601,
                      text='ated',
                      log_prob=-1.2847318649291992,
                      special_token=None),
                Token(id=442,
                      text=' or',
                      log_prob=-6.998573303222656,
                      special_token=None)
            ],
                     top_tokens=[[
                         Token(id=22968,
                               text=' consolid',
                               log_prob=-12.117759704589844,
                               special_token=None),
                         Token(id=2032,
                               text=' big',
                               log_prob=-3.0240092277526855,
                               special_token=None),
                         Token(id=17372,
                               text=' crown',
                               log_prob=-13.409988403320312,
                               special_token=None),
                         Token(id=888,
                               text=' new',
                               log_prob=-4.4099884033203125,
                               special_token=None)
                     ],
                                 [
                                     Token(id=601,
                                           text='ated',
                                           log_prob=-1.2847318649291992,
                                           special_token=None),
                                     Token(id=1028,
                                           text='ator',
                                           log_prob=-0.909731924533844,
                                           special_token=None),
                                     Token(id=1162,
                                           text=' year',
                                           log_prob=-0.8929234743118286,
                                           special_token=None)
                                 ],
                                 [
                                     Token(id=442,
                                           text=' or',
                                           log_prob=-6.998573303222656,
                                           special_token=None),
                                     Token(id=28725,
                                           text=',',
                                           log_prob=-3.7798233032226562,
                                           special_token=None),
                                     Token(id=1622,
                                           text=' New',
                                           log_prob=-4.463325023651123,
                                           special_token=None),
                                     Token(id=576,
                                           text=' of',
                                           log_prob=-4.463325023651123,
                                           special_token=None)
                                 ]],
                     finish_reason='length',
                     cumulative_log_prob=-20.4010648727417,
                     stop_reason=None),
            1:
            Sequence(
                tokens=[
                    Token(id=4292,
                          text=' member',
                          log_prob=-4.2740092277526855,
                          special_token=None),
                    Token(id=302,
                          text=' of',
                          log_prob=-0.03010374866425991,
                          special_token=None),
                    Token(id=272,
                          text=' the',
                          log_prob=-0.5115904808044434,
                          special_token=None)
                ],
                top_tokens=[[
                    Token(id=4292,
                          text=' member',
                          log_prob=-4.2740092277526855,
                          special_token=None),
                    Token(id=2032,
                          text=' big',
                          log_prob=-3.0240092277526855,
                          special_token=None),
                    Token(id=888,
                          text=' new',
                          log_prob=-4.4099884033203125,
                          special_token=None)
                ],
                            [
                                Token(id=302,
                                      text=' of',
                                      log_prob=-0.03010374866425991,
                                      special_token=None),
                                Token(id=235290,
                                      text='-',
                                      log_prob=-2.2026185989379883,
                                      special_token=None),
                                Token(id=578,
                                      text=' and',
                                      log_prob=-2.2026185989379883,
                                      special_token=None)
                            ],
                            [
                                Token(id=272,
                                      text=' the',
                                      log_prob=-0.5115904808044434,
                                      special_token=None),
                                Token(id=169181,
                                      text=' aviator',
                                      log_prob=-8.463325500488281,
                                      special_token=None),
                                Token(id=194366,
                                      text=' Realtor',
                                      log_prob=-2.463325023651123,
                                      special_token=None)
                            ]],
                finish_reason='length',
                cumulative_log_prob=-4.815703457221389,
                stop_reason=None,
            )
        }

        self.assertEqual(len(expected_sequences),
                         len(req.request_output.sequences))
        for seq_index, sequence in expected_sequences.items():
            actual_sequence = req.request_output.sequences[seq_index]
            self.assertEqual(sequence.finish_reason,
                             actual_sequence.finish_reason)
            self.assertEqual(sequence.stop_reason, actual_sequence.stop_reason)
            self.assertEqual(sequence.cumulative_log_prob,
                             actual_sequence.cumulative_log_prob)
            self.assertEqual(len(sequence.tokens), len(actual_sequence.tokens))
            for token_index, token in enumerate(sequence.tokens):
                self.assertTrue(
                    _compare_tokens(token,
                                    actual_sequence.tokens[token_index]))
            for top_tokens_index, top_tokens in enumerate(sequence.top_tokens):
                self.assertEqual(
                    len(top_tokens),
                    len(actual_sequence.top_tokens[top_tokens_index]))
                for token_index, token in enumerate(top_tokens):
                    self.assertTrue(
                        _compare_tokens(
                            token, actual_sequence.top_tokens[top_tokens_index]
                            [token_index]))

    @mock.patch.dict(sys.modules, {'vllm': MagicMock()})
    @mock.patch.dict(sys.modules, {'vllm.inputs': MagicMock()})
    @mock.patch.dict(sys.modules, {'vllm.outputs': MagicMock()})
    @mock.patch.dict(sys.modules, {'vllm.lora.request': MagicMock()})
    @mock.patch(
        'djl_python.rolling_batch.rolling_batch_vllm_utils.vLLMRequestOutput',
        new=MockRequestOutput)
    def test_chunked_prefill_prompt_logprobs(self):
        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        parameters = {
            "max_new_tokens": 3,
            "details": True,
            "decoder_input_details": True,
        }
        server_parameters = parameters.copy()
        server_parameters.pop("details", None)

        request_input = TextInput(request_id=0,
                                  input_text="I am a",
                                  parameters=parameters.copy(),
                                  tokenizer=tokenizer)
        # 1. Creates the request
        req = Request(request_input)
        self.assertEqual(
            repr(
                TextGenerationOutput(
                    request_id=0,
                    input=TextInput(
                        request_id=0,
                        input_text="I am a",
                        parameters=parameters,
                        server_parameters=server_parameters,
                        output_formatter=_json_output_formatter,
                        tokenizer=tokenizer,
                    ),
                    sequences={},
                    finished=False)), repr(req.request_output))

        # 2. Creates the request cache
        mock_request_cache = OrderedDict({
            "test_chunked_request_id": {
                "request_output": req.request_output
            }
        })

        # Test update_request_cache_with_output
        for vllm_request_output in example_chunked_prefill_prompt_logprobs_request_output:
            djl_python.rolling_batch.rolling_batch_vllm_utils.update_request_cache_with_output(
                mock_request_cache, vllm_request_output, tokenizer)

        expected_sequences = {0: Sequence()}
        self.assertEqual(repr(expected_sequences),
                         repr(req.request_output.sequences))

    @mock.patch.dict(sys.modules, {'vllm': MagicMock()})
    @mock.patch.dict(sys.modules, {'vllm.inputs': MagicMock()})
    @mock.patch.dict(sys.modules, {'vllm.outputs': MagicMock()})
    @mock.patch.dict(sys.modules, {'vllm.lora.request': MagicMock()})
    @mock.patch(
        'djl_python.rolling_batch.rolling_batch_vllm_utils.vLLMRequestOutput',
        new=MockRequestOutput)
    def test_chunked_prefill(self):
        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        parameters = {
            "max_new_tokens": 3,
        }
        server_parameters = parameters.copy()
        server_parameters.pop("details", None)

        request_input = TextInput(request_id=0,
                                  input_text="I am a",
                                  parameters=parameters.copy(),
                                  tokenizer=tokenizer)
        # 1. Creates the request
        req = Request(request_input)
        self.assertEqual(
            repr(
                TextGenerationOutput(
                    request_id=0,
                    input=TextInput(
                        request_id=0,
                        input_text="I am a",
                        parameters=parameters,
                        server_parameters=server_parameters,
                        output_formatter=_json_output_formatter,
                        tokenizer=tokenizer,
                    ),
                    sequences={},
                    finished=False)), repr(req.request_output))

        # 2. Creates the request cache
        mock_request_cache = OrderedDict({
            "test_chunked_request_id": {
                "request_output": req.request_output
            }
        })

        # Test update_request_cache_with_output
        for vllm_request_output in example_chunked_prefill_request_output:
            djl_python.rolling_batch.rolling_batch_vllm_utils.update_request_cache_with_output(
                mock_request_cache, vllm_request_output, tokenizer)

        expected_sequences = {0: Sequence()}
        self.assertEqual(repr(expected_sequences),
                         repr(req.request_output.sequences))

    @mock.patch.dict(sys.modules, {'vllm': MagicMock()})
    @mock.patch.dict(sys.modules, {'vllm.inputs': MagicMock()})
    @mock.patch.dict(sys.modules, {'vllm.outputs': MagicMock()})
    @mock.patch.dict(sys.modules, {'vllm.lora.request': MagicMock()})
    @mock.patch(
        'djl_python.rolling_batch.rolling_batch_vllm_utils.vLLMRequestOutput',
        new=MockRequestOutput)
    def test_hidden_states_path_set_when_kv_transfer_params_present(self):
        """kv_transfer_params.hidden_states_path (set by vLLM's
        extract_hidden_states feature) should be copied onto the Sequence."""
        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        parameters = {"max_new_tokens": 3}
        request_input = TextInput(request_id=0,
                                  input_text="I am a",
                                  parameters=parameters.copy(),
                                  tokenizer=tokenizer)
        req = Request(request_input)
        mock_request_cache = OrderedDict({
            "test_hidden_states_request_id": {
                "request_output": req.request_output
            }
        })

        for vllm_request_output in example_hidden_states_request_output:
            djl_python.rolling_batch.rolling_batch_vllm_utils.update_request_cache_with_output(
                mock_request_cache, vllm_request_output, tokenizer)

        self.assertEqual("/tmp/hidden_states/test.safetensors",
                         req.request_output.sequences[0].hidden_states_path)

    @mock.patch.dict(sys.modules, {'vllm': MagicMock()})
    @mock.patch.dict(sys.modules, {'vllm.inputs': MagicMock()})
    @mock.patch.dict(sys.modules, {'vllm.outputs': MagicMock()})
    @mock.patch.dict(sys.modules, {'vllm.lora.request': MagicMock()})
    @mock.patch(
        'djl_python.rolling_batch.rolling_batch_vllm_utils.vLLMRequestOutput',
        new=MockRequestOutput)
    def test_hidden_states_path_absent_when_kv_transfer_params_none(self):
        """kv_transfer_params is None for every config that doesn't use
        extract_hidden_states (the common case) - hidden_states_path must
        stay None, i.e. this must be a no-op."""
        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        parameters = {"max_new_tokens": 3}
        request_input = TextInput(request_id=0,
                                  input_text="I am a",
                                  parameters=parameters.copy(),
                                  tokenizer=tokenizer)
        req = Request(request_input)
        mock_request_cache = OrderedDict({
            "test_no_hidden_states_request_id": {
                "request_output": req.request_output
            }
        })

        for vllm_request_output in example_no_hidden_states_request_output:
            djl_python.rolling_batch.rolling_batch_vllm_utils.update_request_cache_with_output(
                mock_request_cache, vllm_request_output, tokenizer)

        self.assertIsNone(req.request_output.sequences[0].hidden_states_path)

    @mock.patch.dict(sys.modules, {'vllm': _mock_vllm_module()})
    @mock.patch.dict(sys.modules, {'vllm.inputs': MagicMock()})
    @mock.patch.dict(sys.modules, {'vllm.outputs': MagicMock()})
    @mock.patch.dict(sys.modules, {'vllm.lora.request': MagicMock()})
    @mock.patch.dict(sys.modules, {'vllm.sampling_params': MagicMock()})
    @mock.patch.dict(sys.modules, {'vllm.utils': MagicMock()})
    @mock.patch.dict(sys.modules, {'vllm.utils.counter': MagicMock()})
    @mock.patch.dict(sys.modules, {'vllm.utils.argparse_utils': MagicMock()})
    def test_translate_vllm_params_routes_kv_transfer_params_to_extra_args(
            self):
        """kv_transfer_params is not itself a SamplingParams field, so it
        must be moved under extra_args before filter_unused_generation_params
        runs, or it would be silently dropped (see vllm_rolling_batch.py)."""
        from djl_python.rolling_batch.vllm_rolling_batch import VLLMRollingBatch

        parameters = {
            "max_new_tokens": 3,
            "kv_transfer_params": {
                "include_output_tokens": True
            },
        }
        result = VLLMRollingBatch.translate_vllm_params(Mock(), parameters)

        self.assertNotIn("kv_transfer_params", result)
        self.assertEqual({"include_output_tokens": True},
                         result["extra_args"]["kv_transfer_params"])

    @mock.patch.dict(sys.modules, {'vllm': _mock_vllm_module()})
    @mock.patch.dict(sys.modules, {'vllm.inputs': MagicMock()})
    @mock.patch.dict(sys.modules, {'vllm.outputs': MagicMock()})
    @mock.patch.dict(sys.modules, {'vllm.lora.request': MagicMock()})
    @mock.patch.dict(sys.modules, {'vllm.sampling_params': MagicMock()})
    @mock.patch.dict(sys.modules, {'vllm.utils': MagicMock()})
    @mock.patch.dict(sys.modules, {'vllm.utils.counter': MagicMock()})
    @mock.patch.dict(sys.modules, {'vllm.utils.argparse_utils': MagicMock()})
    def test_translate_vllm_params_no_kv_transfer_params_is_noop(self):
        """No kv_transfer_params in the request parameters (the common case)
        must not add an extra_args key that wasn't already there."""
        from djl_python.rolling_batch.vllm_rolling_batch import VLLMRollingBatch

        parameters = {"max_new_tokens": 3}
        result = VLLMRollingBatch.translate_vllm_params(Mock(), parameters)

        self.assertNotIn("kv_transfer_params", result)
        self.assertNotIn("extra_args", result)


class TestByteFallbackSplitCharacters(unittest.TestCase):
    """Sequence text must come from the incremental detokenizer, not from the
    per-token logprobs decode.

    When a multi-byte character's UTF-8 bytes are split across two BPE tokens and
    the second token also continues into the following character, decoding that
    token on its own yields U+FFFD for bytes that were in fact generated. The ids
    below are the real Qwen3 encoding of "客单价": 8508 carries the leading byte of
    客, 43720 carries 客's tail bytes plus 单, and 50292 is 价. Decoding 43720
    alone gives '\ufffd单'; the detokenizer delta for that step is '客单'.

    Whether a character splits at all depends on how BPE merges the text that
    FOLLOWS it, not on the character itself, so these cases hold the character
    fixed and vary the following tokens rather than asserting on a fixed phrase.
    """

    # (token_ids, detokenizer delta for the step, isolated per-token decodes)
    LEAD = ([8508], "", ["\ufffd"])
    MIXED = ([43720], "客单", ["\ufffd单"])

    @staticmethod
    def _drive(steps):
        """Replay DELTA-mode steps through update_multiple_sequences.

        input is left as None deliberately: the unit under test never touches it,
        and this keeps the test free of a tokenizer download.
        """
        request_output = TextGenerationOutput(request_id=0, input=None)
        for i, (token_ids, delta, isolated) in enumerate(steps):
            logprobs = [{
                tid:
                MockLogprob(logprob=-0.5, rank=1, decoded_token=iso)
            } for tid, iso in zip(token_ids, isolated)]
            completion = MockCompletionOutput(
                index=0,
                text=delta,
                token_ids=list(token_ids),
                cumulative_logprob=-1.0,
                logprobs=logprobs,
                finish_reason="length" if i == len(steps) - 1 else None)
            vllm_output = Mock(kv_transfer_params=None)
            vllm_output.outputs = [completion]
            update_multiple_sequences(request_output, vllm_output)
        return request_output.sequences[0]

    def test_split_character_is_not_replaced(self):
        seq = self._drive([self.LEAD, self.MIXED, ([50292], "价", ["价"])])
        text = "".join(t.text for t in seq.tokens)
        self.assertEqual("客单价", text)
        self.assertNotIn("\ufffd", text)
        self.assertEqual([8508, 43720, 50292], [t.id for t in seq.tokens])

    def test_split_character_with_varying_following_context(self):
        # Real Qwen3 ids: 50292 价, 5394 " ok", 198 newline.
        for tail_id, tail_text, expected in [(50292, "价", "客单价"),
                                             (5394, " ok", "客单 ok"),
                                             (198, "\n", "客单\n")]:
            with self.subTest(tail=tail_id):
                seq = self._drive([
                    self.LEAD, self.MIXED, ([tail_id], tail_text, [tail_text])
                ])
                text = "".join(t.text for t in seq.tokens)
                self.assertEqual(expected, text)
                self.assertNotIn("\ufffd", text)

    def test_split_multi_token_step_falls_back_to_last_token(self):
        # A split character in a multi-token step: the decodes cannot
        # reconstruct the delta, so the step text goes to the last token.
        seq = self._drive([([8508, 43720,
                             50292], "客单价", ["\ufffd", "\ufffd单", "价"])])
        self.assertEqual(["", "", "客单价"], [t.text for t in seq.tokens])
        self.assertEqual("客单价", "".join(t.text for t in seq.tokens))
        self.assertEqual([8508, 43720, 50292], [t.id for t in seq.tokens])

    def test_multi_token_step_without_logprobs_does_not_desync(self):
        # A chat request may omit logprobs; a length mismatch on a multi-token
        # step raises rather than silently dropping a token.
        request_output = TextGenerationOutput(request_id=0, input=None)
        completion = MockCompletionOutput(index=0,
                                          text="客单价",
                                          token_ids=[8508, 43720, 50292],
                                          cumulative_logprob=-1.0,
                                          logprobs=None,
                                          finish_reason="length")
        vllm_output = Mock(kv_transfer_params=None)
        vllm_output.outputs = [completion]
        update_multiple_sequences(request_output, vllm_output)
        seq = request_output.sequences[0]
        self.assertEqual([8508, 43720, 50292], [t.id for t in seq.tokens])
        self.assertEqual("客单价", "".join(t.text for t in seq.tokens))

    def test_eos_step_does_not_leak_special_token_text(self):
        # Fires on the eos step of essentially every request: the special
        # token decodes in logprobs but not in the delta, so it is kept out of
        # the generated text.
        seq = self._drive([([9707], "Hello", ["Hello"]),
                           ([151645], "", ["<|im_end|>"])])
        self.assertEqual(["Hello", ""], [t.text for t in seq.tokens])
        self.assertEqual("Hello", "".join(t.text for t in seq.tokens))

    def test_multi_token_step_keeps_reconstructed_prefix_before_split(self):
        # Only the tail that fails to reconstruct the step text is lumped; the
        # leading decodes that match keep their own text. A reasoning delimiter
        # sharing the step with a split character must not be blanked.
        seq = self._drive([([1001, 2002, 3003], "</think>Answer 客",
                            ["</think>", "Answer", "\ufffd"])])
        self.assertEqual(["</think>", "Answer", " 客"],
                         [t.text for t in seq.tokens])
        self.assertEqual("</think>Answer 客",
                         "".join(t.text for t in seq.tokens))

    def test_split_before_delimiter_in_step_coarsens_the_tail(self):
        # Known limitation: decodes cannot be realigned past the first
        # mismatch, so a delimiter after a partial byte is lumped too.
        # generated_text stays exact; per-token attribution coarsens.
        seq = self._drive([([3003, 2002,
                             1001], "客单</think>", ["\ufffd", "单",
                                                   "</think>"])])
        self.assertEqual(["", "", "客单</think>"], [t.text for t in seq.tokens])
        self.assertEqual("客单</think>", "".join(t.text for t in seq.tokens))

    def test_clean_multi_token_step_keeps_per_token_text(self):
        # A multi-id step with no split character: the isolated decodes
        # reconstruct the delta, so each token keeps its own text instead of
        # collapsing onto the last one.
        seq = self._drive([([9707, 1879], "Hello world", ["Hello", " world"])])
        self.assertEqual(["Hello", " world"], [t.text for t in seq.tokens])
        self.assertEqual("Hello world", "".join(t.text for t in seq.tokens))

    def test_generation_ending_mid_character_emits_no_text(self):
        # Generation stopped after the leading byte; vLLM reports no text for
        # a character whose bytes never arrived.
        seq = self._drive([self.LEAD])
        self.assertEqual("", "".join(t.text for t in seq.tokens))

    def test_short_logprobs_still_raises_rather_than_losing_text(self):
        # token_texts is sized from new_logprobs, so a logprobs list shorter than
        # token_ids trips the existing length check. Sizing it from token_ids
        # instead would silently drop the token carrying the step's whole text.
        request_output = TextGenerationOutput(request_id=0, input=None)
        completion = MockCompletionOutput(index=0,
                                          text="客单价",
                                          token_ids=[8508, 43720, 50292],
                                          cumulative_logprob=-1.0,
                                          logprobs=[{
                                              8508:
                                              MockLogprob(
                                                  logprob=-0.5,
                                                  rank=1,
                                                  decoded_token="\ufffd")
                                          }],
                                          finish_reason="length")
        vllm_output = Mock(kv_transfer_params=None)
        vllm_output.outputs = [completion]
        with self.assertRaises(RuntimeError):
            update_multiple_sequences(request_output, vllm_output)

    def test_text_without_split_characters_is_unchanged(self):
        # Real Qwen3 ids for "I am a": [40, 1079, 264].
        seq = self._drive([([40, 1079], "I am", ["I", " am"]),
                           ([264], " a", [" a"])])
        self.assertEqual("I am a", "".join(t.text for t in seq.tokens))

    def test_top_tokens_still_carry_the_isolated_decode(self):
        # Known limitation: top_tokens still carry the isolated decode, so
        # U+FFFD can appear here while the sequence text is clean.
        seq = self._drive([self.MIXED])
        flat = [t for group in seq.top_tokens for t in group]
        self.assertEqual(["\ufffd单"], [t.text for t in flat])
        self.assertEqual(-0.5, flat[0].log_prob)


class TestReleaseDefaultOmpNumThreads(unittest.TestCase):
    """vLLM sizes its own threads only when OMP_NUM_THREADS is unset; a user's value must survive."""

    def _release(self, env):
        from djl_python.rolling_batch.rolling_batch_vllm_utils import release_default_omp_num_threads
        with mock.patch.dict(os.environ, env, clear=True):
            release_default_omp_num_threads()
            return os.environ.get("OMP_NUM_THREADS")

    def test_launcher_default_is_removed(self):
        self.assertIsNone(
            self._release({
                "OMP_NUM_THREADS": "1",
                "LMI_OMP_NUM_THREADS_UNSET": "true"
            }))

    def test_user_value_is_kept(self):
        self.assertEqual(self._release({"OMP_NUM_THREADS": "1"}), "1")
        self.assertEqual(self._release({"OMP_NUM_THREADS": "8"}), "8")


if __name__ == '__main__':
    unittest.main()
