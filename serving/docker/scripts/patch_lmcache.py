#!/usr/bin/env python3
"""Backport LMCache#7442 onto lmcache 0.5.8.

lmcache 0.5.8 reads KVCacheGroup.distinct_specs, which vLLM 0.36.0 does not have, so the
LMCacheMPConnector fails at startup. LMCache#7442 falls back to kv_cache_specs. Fails the build if
the installed lmcache is not 0.5.8 or the code to patch is not found; remove this script once LMI
moves to an lmcache release that includes #7442.
"""
import importlib.metadata
import importlib.util
import sys

EXPECTED_VERSION = "0.5.8"
OLD = """    specs = getattr(group, "kv_cache_specs", None)
    if isinstance(specs, dict):
        return list(group.distinct_specs)
"""
NEW = """    specs = getattr(group, "kv_cache_specs", None)
    if isinstance(specs, dict):
        distinct_specs = getattr(group, "distinct_specs", None)
        return list(specs.values() if distinct_specs is None else distinct_specs)
"""

version = importlib.metadata.version("lmcache")
if version != EXPECTED_VERSION:
    sys.exit(
        f"patch_lmcache.py targets lmcache {EXPECTED_VERSION}, found {version}"
    )
path = importlib.util.find_spec(
    "lmcache.integration.vllm.kv_cache_groups").origin
source = open(path).read()
if source.count(OLD) != 1:
    sys.exit(f"patch_lmcache.py: expected code not found in {path}")
open(path, "w").write(source.replace(OLD, NEW))
print(f"Patched {path} (LMCache#7442)")
