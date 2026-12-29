#!/usr/bin/env python
#
# Copyright 2025 Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"). You may not use this file
# except in compliance with the License. A copy of the License is located at
#
# http://aws.amazon.com/apache2.0/
#
# or in the "LICENSE.txt" file accompanying this file. This file is distributed on an "AS IS"
# BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, express or implied. See the License for
# the specific language governing permissions and limitations under the License.

import json
import logging
import os
import re
import shlex
import shutil
import socket
import subprocess
import yaml
from pathlib import Path
from typing import Dict, Optional

import psutil
from huggingface_hub import HfApi

logger = logging.getLogger(__name__)

LMCACHE_DIR = '/tmp/lmcache'


def get_available_cpu_memory() -> float:
    """
    Get total available CPU memory in GB.
    
    Returns:
        float: Total available CPU memory in GB
    """
    try:
        mem = psutil.virtual_memory()
        mem_gb = mem.available / (1024**3)
        logger.info(f"Total available CPU memory: {mem_gb:.1f}GB")
        return mem_gb
    except Exception as e:
        logger.error(f"Failed to get CPU memory: {e}")
        raise


def calculate_cpu_cache_size(properties: Dict[str, str],
                             model_size_gb: float) -> float:
    """
    Calculate CPU cache size for LMCache based on available memory and TP degree.
    
    Args:
        properties: Serving properties
        model_size_gb: Model size in GB
        
    Returns:
        float: cpu_cache_gb_per_gpu
    """
    tp_degree = int(properties.get("tensor_parallel_degree", 1))

    total_cpu_memory = get_available_cpu_memory()

    # Reserve space: max of 2x model size or 20% of total disk
    total_reserved = max(2 * model_size_gb, 0.2 * total_cpu_memory)
    total_cache_memory = max(0, total_cpu_memory - total_reserved)

    # Divide total cache by TP degree to get cache size per LMCache engine (1 engine per VLLM worker, # of VLLM workers = TP * DP)
    cpu_cache_gb_per_gpu = total_cache_memory / tp_degree

    logger.info(f"CPU cache calculation:")
    logger.info(f"  Model size: {model_size_gb:.1f}GB")
    logger.info(f"  Total CPU memory: {total_cpu_memory:.1f}GB")
    logger.info(
        f"  Reserved CPU memory: {total_reserved:.1f}GB (max of 2x model or 20% of total)"
    )
    logger.info(f"  Total CPU cache: {total_cache_memory:.1f}GB")
    logger.info(
        f"  CPU cache per worker (TP={tp_degree}): {cpu_cache_gb_per_gpu:.1f}GB"
    )

    return cpu_cache_gb_per_gpu


def calculate_disk_cache_size(properties: Dict[str, str],
                              model_size_gb: float) -> float:
    """
    Calculate disk cache size for LMCache based on available disk space and TP degree.
    
    Args:
        properties: Serving properties
        model_size_gb: Model size in GB
        
    Returns:
        float: disk_cache_gb_per_gpu
    """
    tp_degree = int(properties.get("tensor_parallel_degree", 1))

    try:
        stat = shutil.disk_usage('/tmp')  # assumes /tmp is a NVMe
        total_disk_gb = stat.total / (1024**3)
        logger.info(f"Total disk space: {total_disk_gb:.1f}GB")
    except Exception as e:
        logger.warning(f"Could not get disk usage: {e}")
        return 0

    # Reserve space: max of 2x model size or 20% of total disk
    total_reserved = max(2 * model_size_gb, 0.2 * total_disk_gb)
    total_cache_disk = max(0, total_disk_gb - total_reserved)

    # Divide total cache by TP degree to get cache size per LMCache engine (1 engine per VLLM worker, # of VLLM workers = TP * DP)
    disk_cache_gb_per_gpu = total_cache_disk / tp_degree

    logger.info(f"Disk cache calculation:")
    logger.info(f"  Model size: {model_size_gb:.1f}GB")
    logger.info(f"  Total disk: {total_disk_gb:.1f}GB")
    logger.info(
        f"  Reserved disk: {total_reserved:.1f}GB (max of 2x model or 20% of total)"
    )
    logger.info(f"  Total disk cache: {total_cache_disk:.1f}GB")
    logger.info(
        f"  Disk cache per worker (TP={tp_degree}): {disk_cache_gb_per_gpu:.1f}GB"
    )

    return disk_cache_gb_per_gpu


def get_directory_size_gb(path: str) -> float:
    """
    Calculate total size of model files in a directory in GB.
    
    Only counts safetensors OR .bin files to avoid overcounting.
    
    Args:
        path: Path to directory
        
    Returns:
        float: Total size in GB
    """
    safetensors_size = 0
    bin_size = 0

    for dirpath, dirnames, filenames in os.walk(path):
        for filename in filenames:
            filepath = os.path.join(dirpath, filename)
            if os.path.exists(filepath):
                file_size = os.path.getsize(filepath)

                if filename.endswith('.safetensors'):
                    safetensors_size += file_size
                elif filename.endswith('.bin'):
                    bin_size += file_size

    if safetensors_size > 0:
        total_size = safetensors_size
    elif bin_size > 0:
        total_size = bin_size
    else:
        logger.warning(f"No .safetensors or .bin files found in {path}")
        total_size = 0

    size_gb = total_size / (1024**3)
    logger.info(f"Model file size for {path}: {size_gb:.2f}GB")
    return size_gb


def calculate_model_size_from_hf_api(model_id: str) -> float:
    """
    Calculate model size using HuggingFace Hub API.
    
    Args:
        model_id: HuggingFace model ID (e.g., 'meta-llama/Llama-2-7b-hf')
        
    Returns:
        float: Model size in GB
    """
    try:
        logger.info(
            f"Fetching model info from HuggingFace Hub API: {model_id}")

        api = HfApi()
        info = api.model_info(model_id, files_metadata=True)

        safetensors_size = 0
        bin_size = 0

        if hasattr(info, 'siblings') and info.siblings:
            for sibling in info.siblings:
                filename = sibling.rfilename
                size_bytes = sibling.size or 0

                if filename.endswith('.safetensors'):
                    safetensors_size += size_bytes
                elif filename.endswith('.bin'):
                    bin_size += size_bytes

        if safetensors_size > 0:
            total_size_bytes = safetensors_size
            logger.info(f"Using safetensors files for size calculation")
        elif bin_size > 0:
            total_size_bytes = bin_size
            logger.info(f"Using .bin files for size calculation")
        else:
            raise ValueError("No model files found in model metadata")

        size_gb = total_size_bytes / (1024**3)
        logger.info(f"Model size from HF API: {size_gb:.2f}GB")
        return size_gb

    except Exception as e:
        logger.warning(f"Failed to get model size from HF API: {e}")
        raise


def set_lmcache_env_vars(cpu_cache_gb: float, disk_cache_gb: float) -> None:
    """
    Set LMCache environment variables with calculated sizes.
    
    This configures LMCache directly via environment variables instead of using
    a YAML config file.
    
    Args:
        cpu_cache_gb: CPU cache size in GB
        disk_cache_gb: Disk cache size in GB
    """
    # Core cache size settings
    os.environ["LMCACHE_MAX_LOCAL_CPU_SIZE"] = str(int(cpu_cache_gb))
    os.environ["LMCACHE_MAX_LOCAL_DISK_SIZE"] = str(int(disk_cache_gb))
    os.environ["LMCACHE_LOCAL_DISK"] = f'file://{LMCACHE_DIR}/'

    # Enable lazy memory allocator for large CPU caches
    os.environ["LMCACHE_ENABLE_LAZY_MEMORY_ALLOCATOR"] = "true"

    # Set PYTHONHASHSEED for deterministic hashing (required for LMCache)
    os.environ["PYTHONHASHSEED"] = "0"

    # Extra config for O_DIRECT (better disk I/O performance)
    os.environ["LMCACHE_EXTRA_CONFIG"] = '{"use_odirect": true}'

    logger.info(f"Set LMCache environment variables:")
    logger.info(f"  LMCACHE_MAX_LOCAL_CPU_SIZE={int(cpu_cache_gb)}")
    logger.info(f"  LMCACHE_MAX_LOCAL_DISK_SIZE={int(disk_cache_gb)}")
    logger.info(f"  LMCACHE_LOCAL_DISK={LMCACHE_DIR}/")
    logger.info(f"  LMCACHE_ENABLE_LAZY_MEMORY_ALLOCATOR=true")
    logger.info(f"  PYTHONHASHSEED=0")
    logger.info(f"  LMCACHE_EXTRA_CONFIG={{'use_odirect': true}}")


def get_model_size_gb(model_id_or_path: str) -> float:
    """
    Get model size in GB using the best available method.
    
    Two-option approach:
    1. If local directory: Get directory size
    2. If HuggingFace model ID: Use HF API 
    
    Args:
        model_id_or_path: HuggingFace model ID or local path
        
    Returns:
        float: Model size in GB
    """
    if os.path.isdir(model_id_or_path):
        size_gb = get_directory_size_gb(model_id_or_path)
        if size_gb > 0:
            return size_gb
        else:
            raise RuntimeError(
                f"No model files found in directory '{model_id_or_path}'. "
                f"Please ensure the directory contains model artifacts.")

    try:
        return calculate_model_size_from_hf_api(model_id_or_path)
    except Exception as e:
        logger.error(
            f"HF API method failed for model ID '{model_id_or_path}': {e}")
        raise RuntimeError(
            f"Unable to calculate model size for HuggingFace model ID '{model_id_or_path}'. "
            f"Please ensure the model ID is correct and accessible.")


def apply_lmcache_auto_config(model_path: str,
                              properties: Dict[str, str]) -> Dict[str, str]:
    """
    Apply LMCache auto-configuration using total CPU memory.
    
    This function:
    1. Checks if lmcache_auto_config=true
    2. Adds kv_transfer_config for LMCache
    3. Calculates model size
    4. Determines cache configuration using total available CPU memory
    5. Sets LMCache environment variables directly
    
    Args:
        model_path: Path to model (local directory or HuggingFace model ID)
        properties: Dictionary of serving properties
        
    Returns:
        Dict[str, str]: Updated properties with LMCache configuration
    """
    # Check if auto-config is enabled
    if not properties.get("lmcache_auto_config", "false").lower() == "true":
        return properties

    # Fail fast if expert parallelism is enabled
    # EP changes worker count calculation (TP × DP), which auto-config doesn't currently support
    if properties.get("enable_expert_parallel", "false").lower() == "true":
        raise RuntimeError(
            "LMCache auto-configuration does not currently support expert parallelism (option.enable_expert_parallel=true). "
            "Either disable expert parallelism or use manual LMCache configuration with option.lmcache_config_file"
        )

    # Fail fast if lmcache_config_file property is set (manual config file)
    if "lmcache_config_file" in properties:
        raise RuntimeError(
            f"LMCache auto-configuration cannot proceed: option.lmcache_config_file is set to '{properties['lmcache_config_file']}'. "
            f"Auto-configuration is incompatible with manual LMCache configuration files. "
            f"Either remove option.lmcache_config_file or disable auto-configuration "
            f"by setting option.lmcache_auto_config=false")

    # Warn if LMCACHE_* env vars are already set (they will be overwritten)
    lmcache_env_vars = {
        k: v
        for k, v in os.environ.items() if k.startswith("LMCACHE_")
    }
    if lmcache_env_vars:
        env_var_list = ", ".join(
            f"{k}={v}" for k, v in list(lmcache_env_vars.items())[:3])
        logger.warning(
            f"LMCache auto-configuration detected existing LMCACHE environment variables: {env_var_list}. "
            f"Applicable LMCache configuration variables will be overwritten by auto-configuration."
        )

    updated_properties = properties.copy()

    try:
        # Add kv_transfer_config for LMCache integration
        updated_properties["kv_transfer_config"] = json.dumps({
            "kv_connector":
            "LMCacheConnectorV1",
            "kv_role":
            "kv_both"
        })
        logger.info("Added kv_transfer_config for LMCache")

        model_size_gb = get_model_size_gb(model_path)

        cpu_cache_gb = calculate_cpu_cache_size(properties, model_size_gb)

        disk_cache_gb = calculate_disk_cache_size(properties, model_size_gb)

        # Set LMCache configuration via environment variables
        set_lmcache_env_vars(cpu_cache_gb, disk_cache_gb)

        logger.info("LMCache auto-configuration completed successfully")
        logger.info(
            f"Final configuration: CPU cache={cpu_cache_gb:.1f}GB, Disk cache={disk_cache_gb:.1f}GB"
        )

    except Exception as e:
        logger.error(f"LMCache auto-configuration failed: {e}")
        raise RuntimeError(
            f"LMCache auto-configuration failed: {e}. "
            f"Disable auto-configuration by setting option.lmcache_auto_config=false "
            f"and provide a manual LMCache configuration.")

    return updated_properties


MP_CONNECTOR = "LMCacheMPConnector"
LEGACY_CONNECTOR = "LMCacheConnectorV1"

# Every key lmcache 0.5.6 (the last in-process adapter) recognized. It warned about and ignored
# any other key, so those are still ignored; a recognized key with no MP mapping is an error.
_LMCACHE_056_KEYS = frozenset({
    'app_id',
    'audit_actual_remote_url',
    'blend_check_layers',
    'blend_min_tokens',
    'blend_recompute_ratios',
    'blend_special_str',
    'blend_thresholds',
    'blocking_timeout_secs',
    'cache_policy',
    'chunk_size',
    'chunk_statistics_auto_exit_target_unique_chunks',
    'chunk_statistics_auto_exit_timeout_hours',
    'chunk_statistics_auto_start_statistics',
    'chunk_statistics_strategy',
    'controller_pull_url',
    'controller_reply_url',
    'enable_async_loading',
    'enable_blending',
    'enable_chunk_statistics',
    'enable_controller',
    'enable_hidden_state_cache',
    'enable_kv_events',
    'enable_lazy_memory_allocator',
    'enable_p2p',
    'enable_pd',
    'enable_scheduler_bypass_lookup',
    'external_lookup_client',
    'extra_config',
    'gds_backend',
    'gds_buffer_size',
    'gds_path',
    'gds_path_sharding',
    'hidden_state_layers',
    'hidden_states_retrieve_mode',
    'hit_miss_ratio',
    'internal_api_server_enabled',
    'internal_api_server_host',
    'internal_api_server_include_index_list',
    'internal_api_server_port_start',
    'internal_api_server_socket_path_prefix',
    'lazy_memory_expand_trigger_ratio',
    'lazy_memory_initial_ratio',
    'lazy_memory_safe_size',
    'lazy_memory_step_ratio',
    'lmcache_instance_id',
    'lmcache_worker_heartbeat_delay_time',
    'lmcache_worker_heartbeat_time',
    'lmcache_worker_ids',
    'lmcache_worker_ports',
    'local_cpu',
    'local_cpu_use_hugepages',
    'local_disk',
    'local_disk_path_sharding',
    'lookup_server_worker_ids',
    'lookup_timeout_ms',
    'maru_path',
    'maru_pool_size',
    'max_hidden_state_cpu_size',
    'max_local_cpu_size',
    'max_local_disk_size',
    'min_retrieve_tokens',
    'mp_host',
    'mp_port',
    'nixl_backends',
    'nixl_buffer_device',
    'nixl_buffer_size',
    'numa_mode',
    'p2p_host',
    'p2p_init_ports',
    'p2p_lookup_ports',
    'pd_allocation_timeout_sec',
    'pd_backend_mode',
    'pd_bidirectional',
    'pd_buffer_device',
    'pd_buffer_size',
    'pd_condition_poll_interval_sec',
    'pd_max_prefill_len',
    'pd_peer_alloc_port',
    'pd_peer_host',
    'pd_peer_init_port',
    'pd_peer_query_port',
    'pd_proxy_host',
    'pd_proxy_port',
    'pd_role',
    'pd_shutdown_timeout_sec',
    'pd_skip_proxy_notification',
    'pin_check_interval_sec',
    'pin_timeout_sec',
    'pre_caching_hash_algorithm',
    'priority_limit',
    'py_enable_gc',
    'remote_config_url',
    'remote_serde',
    'remote_storage_plugins',
    'remote_url',
    'reserve_local_cpu_size',
    'retrieve_locations',
    'run_script_api_enabled',
    'runtime_plugin_locations',
    'save_decode_cache',
    'save_unfull_chunk',
    'script_allowed_imports',
    'storage_plugins',
    'store_location',
    'transfer_channel',
    'use_gds',
    'use_gpu_connector_v3',
    'use_layerwise',
})
_MAPPED_LMCACHE_KEYS = {
    "chunk_size", "local_cpu", "max_local_cpu_size", "local_cpu_use_hugepages",
    "enable_lazy_memory_allocator", "local_disk", "max_local_disk_size",
    "remote_url", "save_unfull_chunk", "save_decode_cache", "mp_host",
    "mp_port", "cache_policy", "extra_config"
}
# Recognized settings with no MP server equivalent that do not change what is cached: the MP
# server owns serialization, remote timeouts and process identity.
_IGNORED_LMCACHE_KEYS = {
    "remote_serde", "blocking_timeout_secs", "lmcache_instance_id",
    "py_enable_gc"
}
_MAPPED_EXTRA_KEYS = {"use_odirect", "s3_region", "s3_num_io_threads"}
_IGNORED_EXTRA_KEYS = {"save_chunk_meta", "s3_endpoint_url"}


def _parse_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def _load_lmcache_settings() -> Dict:
    """Return in-process lmcache settings from LMCACHE_CONFIG_FILE, else from LMCACHE_* env vars."""
    config_file = os.environ.get("LMCACHE_CONFIG_FILE")
    if config_file:
        with open(config_file) as f:
            return yaml.safe_load(f) or {}
    settings = {}
    for key in _LMCACHE_056_KEYS:
        value = os.environ.get(f"LMCACHE_{key.upper()}")
        if value is None:
            continue
        settings[key] = json.loads(value) if key == "extra_config" else value
    return settings


def _fs_adapter(base_path: str, extra: Dict, max_gb=None) -> Dict:
    adapter = {
        "type": "fs_native",
        "base_path": base_path,
        "use_odirect": _parse_bool(extra.get("use_odirect", False)),
    }
    if max_gb is not None:
        adapter["max_capacity_gb"] = float(max_gb)
    return adapter


def _s3_endpoint(remote_url: str, region: str) -> str:
    """Return the virtual-hosted S3 endpoint for `s3://<bucket>` or `s3://<bucket>.<host>`."""
    target = remote_url[len("s3://"):].rstrip("/")
    if not target or "/" in target:
        raise ValueError(
            f"LMCache remote_url {remote_url!r} is not supported with {MP_CONNECTOR}: "
            "use s3://<bucket> or s3://<bucket>.<endpoint host>, without a key prefix"
        )
    if "." in target:
        # lmcache 0.5.6 used everything after s3:// as the endpoint host
        return target
    suffix = "amazonaws.com.cn" if region.startswith(
        "cn-") else "amazonaws.com"
    return f"{target}.s3.{region}.{suffix}"


def _l2_adapter_for_remote(remote_url: str, extra: Dict) -> Dict:
    if remote_url.startswith("fs://"):
        return _fs_adapter(remote_url[len("fs://"):], extra)
    if remote_url.startswith("redis://"):
        host_port = remote_url[len("redis://"):].rstrip("/")
        host, _, port = host_port.partition(":")
        return {"type": "resp", "host": host, "port": int(port or 6379)}
    if remote_url.startswith("s3://"):
        region = extra.get("s3_region")
        if not region:
            raise ValueError(
                "LMCache remote_url s3:// needs extra_config.s3_region")
        adapter = {
            "type": "s3",
            "s3_endpoint": _s3_endpoint(remote_url, region),
            "s3_region": region,
        }
        if "s3_num_io_threads" in extra:
            adapter["s3_num_io_threads"] = int(extra["s3_num_io_threads"])
        return adapter
    raise ValueError(
        f"LMCache remote_url {remote_url!r} is not supported; use redis://, s3:// or fs://"
    )


def build_mp_server_args(settings: Dict) -> list:
    """Translate in-process lmcache settings into lmcache MP server arguments."""
    extra = settings.get("extra_config") or {}
    unrecognized = sorted(set(settings) - _LMCACHE_056_KEYS)
    if unrecognized:
        logger.warning(
            f"Ignoring unrecognized LMCache settings: {unrecognized}")
    unsupported = sorted((set(settings) & _LMCACHE_056_KEYS) -
                         _MAPPED_LMCACHE_KEYS - _IGNORED_LMCACHE_KEYS)
    unsupported += sorted(f"extra_config.{k}" for k in set(extra) -
                          _MAPPED_EXTRA_KEYS - _IGNORED_EXTRA_KEYS)
    if unsupported:
        raise ValueError(
            f"LMCache settings not supported with {MP_CONNECTOR}: {unsupported}"
        )
    ignored = sorted(
        (set(settings) & _IGNORED_LMCACHE_KEYS)
        | {f"extra_config.{k}"
           for k in set(extra) & _IGNORED_EXTRA_KEYS})
    if ignored:
        logger.warning(
            f"Ignoring LMCache settings the {MP_CONNECTOR} server does not use: {ignored}"
        )
    if "s3_endpoint_url" in extra:
        logger.warning(
            "extra_config.s3_endpoint_url is not used; to reach a custom or VPC "
            "endpoint, set remote_url to s3://<bucket>.<endpoint host>")

    args = []
    if "chunk_size" in settings:
        args += ["--chunk-size", str(int(settings["chunk_size"]))]
    if not _parse_bool(settings.get("local_cpu", True)):
        logger.info(
            f"local_cpu=false: {MP_CONNECTOR} always keeps a CPU (L1) tier, sized by max_local_cpu_size"
        )
    args += [
        "--l1-size-gb",
        str(float(settings.get("max_local_cpu_size", 5.0)))
    ]
    policy = str(settings.get("cache_policy", "LRU")).upper()
    if policy != "LRU":
        raise ValueError(
            f"LMCache cache_policy {policy!r} is not supported with {MP_CONNECTOR}; use LRU"
        )
    args += ["--eviction-policy", "LRU"]
    if _parse_bool(settings.get("local_cpu_use_hugepages", False)):
        args.append("--l1-use-hugepages")
    if "enable_lazy_memory_allocator" in settings:
        lazy = _parse_bool(settings["enable_lazy_memory_allocator"])
        args.append("--l1-use-lazy" if lazy else "--no-l1-use-lazy")
    local_disk = settings.get("local_disk")
    if local_disk:
        if not str(local_disk).startswith("file://"):
            raise ValueError(
                f"LMCache local_disk must be a file:// URL, got {local_disk!r}"
            )
        args += [
            "--l2-adapter",
            json.dumps(
                _fs_adapter(
                    str(local_disk)[len("file://"):], extra,
                    settings.get("max_local_disk_size")))
        ]
    remote_url = settings.get("remote_url")
    if remote_url:
        args += [
            "--l2-adapter",
            json.dumps(_l2_adapter_for_remote(str(remote_url), extra))
        ]
    return args


def _free_port(host: str) -> int:
    """
    A port the OS reports free on host. Fixed ports collide: under host networking 127.0.0.1 is the
    host's loopback, and each model replica on a host starts its own lmcache server.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return s.getsockname()[1]


def to_mp_kv_transfer_config(properties: Dict[str, str]) -> Dict[str, str]:
    """
    Rewrite an LMCacheConnectorV1 kv_transfer_config to LMCacheMPConnector with server autostart.

    vLLM >= 0.34 no longer works with lmcache's in-process adapter. The lmcache settings the
    in-process adapter read (LMCACHE_CONFIG_FILE or LMCACHE_* env vars) become arguments of a local
    lmcache MP server, which TP worker 0 starts. Any other kv_transfer_config is returned unchanged.
    """
    raw = properties.get("kv_transfer_config")
    if not raw:
        return properties
    kv_config = json.loads(raw) if isinstance(raw, str) else dict(raw)
    if kv_config.get("kv_connector") != LEGACY_CONNECTOR:
        return properties

    settings = _load_lmcache_settings()
    bind_host = str(settings.get("mp_host", "127.0.0.1")).split("://")[-1]
    port = int(settings["mp_port"]) if "mp_port" in settings else _free_port(
        bind_host)
    # The MP server also serves HTTP, by default on 8080, which is DJL Serving's own port.
    http_port = _free_port(bind_host)
    while http_port == port:
        http_port = _free_port(bind_host)
    server_args = build_mp_server_args(settings) + [
        "--http-port", str(http_port)
    ]
    host = f"tcp://{bind_host}"
    generated = {
        "lmcache.mp.autostart": True,
        "lmcache.mp.host": host,
        "lmcache.mp.port": port,
        "lmcache.mp.autostart.server_args": shlex.join(server_args),
    }
    for key in ("save_unfull_chunk", "save_decode_cache"):
        if key in settings:
            generated[f"lmcache.mp.{key}"] = _parse_bool(settings[key])
    generated.update(kv_config.get("kv_connector_extra_config") or {})
    kv_config["kv_connector"] = MP_CONNECTOR
    kv_config["kv_connector_extra_config"] = generated
    logger.info(
        f"Using {MP_CONNECTOR} (lmcache MP server on {host}:{port}) for {LEGACY_CONNECTOR}: "
        f"{generated['lmcache.mp.autostart.server_args']}")
    updated = dict(properties)
    updated["kv_transfer_config"] = json.dumps(kv_config)
    return updated
