#!/usr/bin/env python
#
# Copyright 2024 Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"). You may not use this file
# except in compliance with the License. A copy of the License is located at
#
# http://aws.amazon.com/apache2.0/
#
# or in the "LICENSE.txt" file accompanying this file. This file is distributed on an "AS IS"
# BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, express or implied. See the License for
# the specific language governing permissions and limitations under the License.
import logging
import os
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Callable

from djl_python import Input
from djl_python.chat_completions.chat_utils import is_chat_completions_request, parse_chat_completions_request
from djl_python.encode_decode import decode
from djl_python.properties_manager.properties import is_rolling_batch_enabled
from djl_python.request import Request
from djl_python.request_io import TextInput, RequestInput
from djl_python.three_p.three_p_utils import parse_3p_request

SAGEMAKER_ADAPTER_IDENTIFIER_HEADER = "X-Amzn-SageMaker-Adapter-Identifier"


def input_formatter(function):
    """
    Decorator for input_formatter. User just need to annotate @input_formatter for their custom defined function.
    :param function:  Decorator takes in the function and adds an attribute.
    :return:
    """
    # adding an attribute to the function, which is used to find the decorated function.
    function.is_input_formatter = True
    return function


def prediction_handler(function):
    """
    Decorator for prediction_handler. User just need to annotate @prediction_handler for their custom defined function.
    :param function:  Decorator takes in the function and adds an attribute.
    :return:
    """
    # adding an attribute to the function, which is used to find the decorated function.
    function.is_prediction_handler = True
    return function


def init_handler(function):
    """
    Decorator for init_handler. User just need to annotate @init_handler for their custom defined function.
    :param function:  Decorator takes in the function and adds an attribute.
    :return:
    """
    # adding an attribute to the function, which is used to find the decorated function.
    function.is_init_handler = True
    return function


@dataclass
class ParsedInput:
    errors: dict = field(default_factory=lambda: {})
    requests: List[Request] = field(default_factory=lambda: [])
    batch: List = field(default_factory=lambda: [])


def get_batch_start_id(batch, **kwargs):
    if kwargs.get("is_rolling_batch"):
        # for rolling batch, we only need to parse the new requests, as the active requests kept in cache.
        rolling_batch = kwargs.get("rolling_batch")
        active_requests_len = len(rolling_batch.active_requests)
        batch_size = len(batch)
        if batch_size > active_requests_len:
            # if batch_size > active_requests_len, then new requests are received
            return active_requests_len
        else:
            # no new requests are received, so sending batch_size, nothing will be parsed.
            return batch_size
    else:
        # for non-rolling batch, python process only receives new requests.
        return 0


def parse_input_with_formatter(inputs: Input, **kwargs) -> ParsedInput:
    """
    Preprocessing function that extracts information from Input objects.
    :param inputs :(Input) a batch of inputs, each corresponding to a new request

    :return parsed_input: object of data class that contains all parsed input details
    """

    errors = {}
    requests = []
    batch = inputs.get_batches()
    configs = kwargs.get("configs")
    kwargs["is_rolling_batch"] = is_rolling_batch_enabled(
        configs.rolling_batch)
    req_id_counter = get_req_id_counter(kwargs)
    start_batch_id = get_batch_start_id(batch, **kwargs)
    input_formatter_function = configs.input_formatter if configs.input_formatter else format_input
    for i in range(start_batch_id, len(batch)):
        input_item = batch[i]
        client_request_id = input_item.get_property("requestId")
        try:
            # input formatter can be user written as well. We look for model.py and search for the decorator.
            request_input = input_formatter_function(input_item, **kwargs)

            # populate additional information in request_input
            request_id = req_id_counter.next_id() if req_id_counter else i
            request_input.request_id = request_id
            request_input.client_request_id = client_request_id
            request_input.tokenizer = kwargs.get("tokenizer")
            request_input.tgi_compat = configs.tgi_compat

            # We add server maintained parameters
            add_server_maintained_params(request_input, input_item, **kwargs)
            request = Request(request_input=request_input)
            requests.append(request)
            logging.info(
                f"[RequestId={client_request_id}] parsed and scheduled for inference"
            )
        except Exception as e:  # pylint: disable=broad-except
            err_msg = "Input Parsing failed. Ensure that the request payload is valid. "
            # str(e) for KeyError only yields the name of the key, which isn't useful as a response to the client
            if isinstance(e, KeyError):
                err_msg += f"Invalid Request Property: {e}"
            else:
                err_msg += str(e)
            errors[i] = err_msg
            logging.warning(f"[RequestId={client_request_id}" + err_msg,
                            exc_info=True)
            continue

    return ParsedInput(errors=errors, requests=requests, batch=batch)


def get_req_id_counter(kwargs):
    req_id_counter = None
    if kwargs.get("is_rolling_batch"):
        req_id_counter = kwargs.get("rolling_batch").req_id_counter
    return req_id_counter


def format_input(input_item: Input, **kwargs) -> RequestInput:
    # TODO: Decide whether it is a text input based on content-type
    request_input = TextInput()
    content_type = input_item.get_property("Content-Type")
    input_map = decode(input_item, content_type)
    parse_text_inputs_params(request_input, input_item, input_map, **kwargs)
    parse_adapters(request_input, input_item, input_map, **kwargs)
    return request_input


def parse_text_inputs_params(request_input: TextInput, input_item: Input,
                             input_map: Dict, **kwargs):
    invoke_type = input_item.get_property("X-Amzn-SageMaker-Forwarded-Api")
    tokenizer = kwargs.get("tokenizer")
    image_token = kwargs.get("image_placeholder_token")
    configs = kwargs.get("configs")
    is_mistral_tokenizer = kwargs.get("is_mistral_tokenizer", False)
    is_rolling_batch = kwargs.get("is_rolling_batch", False)
    is_bedrock = False
    if configs is not None:
        is_bedrock = configs.bedrock_compat
    if is_chat_completions_request(input_map):
        rolling_batch = kwargs.get("rolling_batch")
        if rolling_batch is not None and rolling_batch.use_vllm_chat_completions(
        ):
            # we only import this here as we know we're in a vllm context - ensures no bad imports for trtllm
            from djl_python.chat_completions.vllm_chat_utils import parse_chat_completions_request_vllm
            inputs, param = parse_chat_completions_request_vllm(
                input_map,
                rolling_batch,
                tokenizer,
            )
        else:
            inputs, param = parse_chat_completions_request(
                input_map,
                kwargs.get("is_rolling_batch"),
                tokenizer,
                image_token=image_token,
                configs=configs,
                is_mistral_tokenizer=is_mistral_tokenizer,
            )
    elif is_bedrock:
        inputs, param = parse_3p_request(input_map,
                                         kwargs.get("is_rolling_batch"),
                                         tokenizer, invoke_type)
    elif is_rolling_batch:
        inputs, param = parse_lmi_default_request_rolling_batch(input_map)
    else:
        inputs = input_map.pop("inputs", input_map)
        param = input_map.pop("parameters", {})

    request_input.input_text = inputs
    request_input.parameters = param

    # TODO: Instead of modifying user parameters, maintain this in server_parameters.
    #  Added here for backward compatibility
    # re-organize the parameters
    if "cached_prompt" in input_map:
        request_input.parameters["cached_prompt"] = input_map.pop(
            "cached_prompt")

    _remove_loading_options(request_input.parameters, configs)


# Where model code is fetched from is decided when the model is deployed, so
# these keys are never taken from a request. None of them is a generation
# option.
_FETCH_OPTION_KEYS = frozenset({
    "cache_dir",
    "force_download",
    "local_files_only",
    "proxies",
    "repo_type",
    "revision",
    "subfolder",
    "token",
    "tqdm_class",
    "user_agent",
    # Older transformers releases also accept these two.
    "use_auth_token",
    "resume_download",
})

# Keys that select code for the worker to run. Some models' generate() pass
# "<prefix>_<name>" on to a sub-model's generate() as "<name>", so a key that
# ends with "_<name>" counts as well.
_CODE_OPTION_KEYS = ("custom_generate", "trust_remote_code")

# Prefixes that models' generate() remove before passing keyword arguments on
# to a sub-model: SeamlessM4T ("text_", "speech_"), Bark ("semantic_",
# "coarse_", "fine_"), Qwen2.5-Omni and Qwen3-Omni ("thinker_", "talker_",
# "token2wav_") and Moshi ("depth_decoder_"). Internal keys and the keys in
# _FETCH_OPTION_KEYS also count after one of these prefixes.
_SUB_MODEL_PREFIXES = ("text_", "speech_", "semantic_", "coarse_", "fine_",
                       "thinker_", "talker_", "token2wav_", "depth_decoder_")

# Request parameters that transformers pipelines pass on to generate() as a
# dict of keyword arguments, so the keys above are removed inside them too.
# For example, the automatic-speech-recognition, image-text-to-text and
# text-to-audio pipelines read "generate_kwargs", and text-to-audio also reads
# "forward_params".
_GENERATE_ARGUMENT_DICTS = ("generate_kwargs", "forward_params")

# Limits for the single warning logged per request.
_MAX_LOGGED_KEYS = 5
_MAX_LOGGED_KEY_LENGTH = 64


def _secure_mode_enabled() -> bool:
    # Same reading as the server side: only the literal "true", any case.
    return os.environ.get("SAGEMAKER_SECURE_MODE", "").lower() == "true"


def _printable_key(key: str) -> str:
    key = key[:_MAX_LOGGED_KEY_LENGTH]
    return "".join(c if c.isprintable() else "?" for c in key)


def _loading_option(key: str) -> Optional[str]:
    """
    Returns which loading option a request key sets: a name in
    ``_CODE_OPTION_KEYS`` or ``_FETCH_OPTION_KEYS``, ``"_"`` for an internal
    key, or None for any other key.
    """
    if key.startswith("_"):
        return "_"
    for name in _CODE_OPTION_KEYS:
        if key == name or key.endswith("_" + name):
            return name
    names = [key]
    names.extend(key[len(prefix):] for prefix in _SUB_MODEL_PREFIXES
                 if key.startswith(prefix))
    for name in names:
        if name.startswith("_"):
            return "_"
        if name in _FETCH_OPTION_KEYS:
            return name
    return None


def _remove_loading_options(parameters, configs) -> None:
    """
    Removes options from request parameters that select code for the model
    server to load, or where it is fetched from. Which code may run is decided
    when the model is deployed, not per request.

    These are always removed: ``custom_generate``, every key that starts with
    an underscore (such keys are internal), and the keys that choose where
    model code is fetched from (``revision``, ``cache_dir``, ``token`` and the
    others in ``_FETCH_OPTION_KEYS``). ``trust_remote_code`` is kept only when
    the model was deployed with ``option.trust_remote_code=true`` and Secure
    Mode is off, because transformers requires it per call for some decoding
    methods (for example contrastive search and group beam search). In Secure
    Mode it is always removed, whatever ``SAGEMAKER_SECURITY_CONTROLS`` lists.

    A key also counts with a sub-model prefix, as ``_loading_option``
    describes. Keys are removed from the top level of ``parameters`` and from
    the dicts in ``_GENERATE_ARGUMENT_DICTS``, which pipelines pass on to
    generate(). Values nested anywhere else, such as tool definitions, are
    left unchanged.

    One warning is logged per request that had keys removed. It gives the
    number of keys, the reasons and at most the first few key names, cut to a
    fixed length. Values are never logged.
    """
    if not isinstance(parameters, dict):
        return
    if _secure_mode_enabled():
        flag_reason = "trust_remote_code is not allowed in Secure Mode"
    elif not getattr(configs, "trust_remote_code", False):
        flag_reason = ("set option.trust_remote_code=true when deploying the "
                       "model to allow trust_remote_code")
    else:
        flag_reason = None

    removed = []
    reasons = []
    targets = [parameters]
    targets.extend(parameters[name] for name in _GENERATE_ARGUMENT_DICTS
                   if isinstance(parameters.get(name), dict))
    for item in targets:
        for key in list(item.keys()):
            if not isinstance(key, str):
                continue
            option = _loading_option(key)
            if option is None:
                continue
            if option == "custom_generate":
                reason = ("custom_generate can only be set when the model is "
                          "deployed")
            elif option == "_":
                reason = "keys starting with an underscore are internal"
            elif option == "trust_remote_code":
                if flag_reason is None:
                    continue
                reason = flag_reason
            else:
                reason = ("where model code is fetched from is decided when "
                          "the model is deployed")
            del item[key]
            removed.append(key)
            if reason not in reasons:
                reasons.append(reason)

    if removed:
        # Log key names only, never values.
        names = ", ".join(f"'{_printable_key(k)}'"
                          for k in removed[:_MAX_LOGGED_KEYS])
        if len(removed) > _MAX_LOGGED_KEYS:
            names += f" and {len(removed) - _MAX_LOGGED_KEYS} more"
        logging.warning(f"Ignoring {len(removed)} request parameter(s) "
                        f"({names}): {'; '.join(reasons)}")


def add_server_maintained_params(request_input: RequestInput,
                                 input_item: Input, **kwargs):
    """
    Add some additional parameters for djl serving to do some work that are necessary.

    :param request_input: request_input
    :param input_item: Input object
    :param kwargs: other parameters that are needed.
    """
    request_input.server_parameters = request_input.parameters.copy()
    # Per request streaming is only supported by rolling batch
    if "seed" not in request_input.server_parameters:
        # set server provided seed if seed is not part of request
        if input_item.contains_key("seed"):
            request_input.server_parameters["seed"] = input_item.get_as_string(
                key="seed")

    # setting the output formatter
    if not "output_formatter" in request_input.server_parameters:
        request_input.server_parameters["output_formatter"] = kwargs.get(
            "configs").output_formatter

    output_formatter = request_input.server_parameters["output_formatter"]
    if output_formatter == "json" or output_formatter == "sse":
        request_input.tgi_compat = kwargs.get("configs").tgi_compat


def parse_adapters(request_input: TextInput, input_item: Input,
                   input_map: Dict, **kwargs):
    configs = kwargs.get("configs")
    if hasattr(configs, "enable_lora") and configs.enable_lora:
        adapter_registry = kwargs.get("adapter_registry")
        input_len = len(request_input.input_text) if isinstance(
            request_input.input_text, list) else 1
        adapters_data = _fetch_adapters_from_input(input_map, input_item,
                                                   adapter_registry)
        if adapters_data:
            if input_len != len(adapters_data):
                raise ValueError(
                    f"Number of adapters is not equal to the number of inputs")
            if len(adapters_data) == 1:
                adapters_data = adapters_data[0]
            request_input.adapters = adapters_data


def _fetch_adapters_from_input(input_map: dict, input_item: Input,
                               adapter_registry):
    adapters_per_item = []
    if "adapters" in input_map:
        adapters_per_item = input_map.pop("adapters", [])

    # check content, possible in workflow approach
    if input_item.contains_key("adapter"):
        adapters_per_item = input_item.get_as_string("adapter")

    # check properties, possible from header
    adapter_alias = None
    if SAGEMAKER_ADAPTER_IDENTIFIER_HEADER in input_item.get_properties():
        adapters_per_item = input_item.get_property(
            SAGEMAKER_ADAPTER_IDENTIFIER_HEADER)
        adapter_alias = input_item.get_property(
            "X-Amzn-SageMaker-Adapter-Alias")

    logging.debug(f"Using adapter {adapter_alias or adapters_per_item}")

    if not isinstance(adapters_per_item, list):
        adapters_per_item = [adapters_per_item]

    adapters_data = []
    for adapter_name in adapters_per_item:
        if adapter_name and adapter_name not in adapter_registry:
            raise ValueError(
                f"Adapter {adapter_alias or adapter_name} is not registered")

        # lookup the adapter registry to get the adapter details of the registered adapter.
        adapters_data.append(adapter_registry.get(adapter_name))
    return adapters_data


def parse_lmi_default_request_rolling_batch(payload):
    if not isinstance(payload, dict):
        raise ValueError(
            f"Invalid request payload. Request payload should be a json object specifying the 'inputs' field. Received payload {payload}"
        )

    inputs = payload.get("inputs", None)
    if inputs is None:
        raise ValueError(
            f"Invalid request payload. Request payload should be a json object specifying the 'inputs' field. Received payload {payload}"
        )

    if not isinstance(inputs, str):
        raise ValueError(
            f"Invalid request payload. The 'inputs' field must be a string. Received type {type(inputs)}"
        )

    if len(inputs) == 0:
        raise ValueError(
            f"Invalid request payload. The 'inputs' field does not contain any content. Received payload {payload}"
        )

    parameters = payload.get("parameters", {})
    if not isinstance(parameters, dict):
        raise ValueError(
            f"Invalid request payload. 'parameters' must be provided as an object of key-value pairs. Received payload {payload}"
        )

    parameters["stream"] = payload.get("stream", False)
    return inputs, parameters
