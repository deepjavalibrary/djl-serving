# LMCache User Guide

## Overview

LMCache stores KV cache outside the GPU so that requests sharing a prefix can reuse it instead of
recomputing it. The cache can live in CPU memory, on local disk, in Redis or in S3.

## How LMI runs LMCache

vLLM 0.34 and later no longer work with LMCache's in-process connector. LMI therefore serves an
`LMCacheConnectorV1` configuration through vLLM's `LMCacheMPConnector`: before the engine starts, LMI
rewrites the connector and turns your LMCache settings into arguments for a local LMCache server.
Each model replica's first tensor-parallel worker starts its own server, and the replica's other
workers wait for it. The server listens on `127.0.0.1`, on two ports the operating system reports
free at startup (one for the cache protocol, one for its HTTP endpoint), so it does not collide with
other replicas or, under host networking, with other services on the host. Your existing configuration keeps working; the container log shows the translated server
arguments on a line starting with `Using LMCacheMPConnector`.

A `kv_transfer_config` that already names `LMCacheMPConnector` is passed to vLLM unchanged.

## Configuration

Add to `serving.properties`:

```properties
option.kv_transfer_config={"kv_connector":"LMCacheConnectorV1", "kv_role":"kv_both"}
```

Then configure the cache in one of three ways:

- `option.lmcache_config_file=<file>`: a YAML file, as an absolute path or relative to the model
  directory.
- `LMCACHE_<SETTING>` environment variables, for example `LMCACHE_MAX_LOCAL_CPU_SIZE=20`. These are
  used only when no config file is set.
- `option.lmcache_auto_config=true`: LMI sizes a CPU and a local-disk tier from the model size and
  the instance's memory and disk. It cannot be combined with `option.lmcache_config_file`.

With none of these, the cache is 5 GB of CPU memory.

## Settings

| Setting | Effect |
|---|---|
| `chunk_size` | Tokens per cached chunk |
| `max_local_cpu_size` | CPU cache size in GB (default 5.0) |
| `local_cpu` | `false` is accepted, but a CPU cache of `max_local_cpu_size` is always kept |
| `local_cpu_use_hugepages`, `enable_lazy_memory_allocator` | CPU cache allocation options |
| `local_disk` (`file://<dir>`) and `max_local_disk_size` | Disk cache in `<dir>`, at most `max_local_disk_size` GB |
| `extra_config.use_odirect` | Use O_DIRECT for the disk cache |
| `remote_url: redis://<host>:<port>` | Redis cache |
| `remote_url: s3://<bucket>` with `extra_config.s3_region` (and optionally `s3_num_io_threads`) | S3 cache at the bucket's regional endpoint (`amazonaws.com.cn` in China regions). For a VPC or custom endpoint, use `s3://<bucket>.<endpoint host>`. Key prefixes (`s3://<bucket>/<prefix>`) are not supported. Credentials come from the standard AWS chain (for example the SageMaker execution role) |
| `remote_url: fs://<dir>` | Cache on a shared file system, for example a mounted FSx or EFS volume |
| `save_unfull_chunk`, `save_decode_cache` | Whether partial chunks and decode-phase KV are saved |
| `mp_host`, `mp_port` | Where the local LMCache server listens (default `127.0.0.1` and a free port). Setting `mp_port` gives every replica the same port, so set it only with one replica per instance |
| `cache_policy` | Only `LRU` (the default) is supported |

`remote_serde`, `blocking_timeout_secs`, `lmcache_instance_id`, `py_enable_gc`,
`extra_config.save_chunk_meta` and `extra_config.s3_endpoint_url` are accepted and ignored, because
the LMCache server handles serialization and timeouts itself, and LMCache never read
`s3_endpoint_url` (the S3 endpoint comes from `remote_url`). Other LMCache settings, such
as the `pd_*`, `nixl_*`, `gds_*` and P2P settings, are rejected at startup with an error that names
them.

## Examples

CPU only:

```yaml
chunk_size: 256
max_local_cpu_size: 20.0
```

CPU and local disk:

```yaml
chunk_size: 256
max_local_cpu_size: 5.0
local_disk: "file:///tmp/lmcache/"
max_local_disk_size: 100.0
extra_config: {'use_odirect': True}
```

Redis:

```yaml
chunk_size: 256
remote_url: "redis://my-redis.example.internal:6379"
```

S3:

```yaml
chunk_size: 256
remote_url: "s3://my-kv-cache-bucket"
extra_config:
  s3_region: "us-east-1"
```

`serving.properties`:

```properties
engine=Python
option.model_id=s3://djl-llm/llama-3-8b-instruct-hf/
option.tensor_parallel_degree=4
option.kv_transfer_config={"kv_connector":"LMCacheConnectorV1", "kv_role":"kv_both"}
option.lmcache_config_file=lmcache_config.yaml
```

## Requirements

- `kv_role` must be `kv_both`.
- The disk cache directory must be writable by the container.
