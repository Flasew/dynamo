# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Say what a launcher start runs: the KVCR and the vLLM that Python imports here, and the
transports KV travels over between workers. serve.sh prints these three lines at every
start; `python3 stack_info.py` prints them without starting anything.

Nothing here needs a GPU and nothing here stops a launcher: what cannot be found out is
said in the line.

A commit is reported only where the installation recorded one:
  KVCR  the distribution's direct_url.json (PEP 610). pip writes it for an install from a
        git URL, and an image build can write it for files it took from a checkout. It
        counts only if the KVCR that Python imports is that distribution's.
  vLLM  the VLLM_BUILD_COMMIT variable, which vLLM's images set, or else direct_url.json.
"""

import importlib.util
import json
import os
import sys
from importlib import metadata

# Resolve imports as the frontend and the workers do. They start with `python3 -m`, which
# looks in the current directory first; a script looks in its own directory instead.
if sys.path and os.path.abspath(sys.path[0]) == os.path.dirname(os.path.abspath(__file__)):
    sys.path[0] = ""

RDMA_PREFIXES = ("rc", "dc", "ud")
RDMA_NAMES = ("ib", "all")


def recorded(name, path):
    """(version, commit, where the commit is from) of the package directory `path`, as far
    as the installed distribution `name` recorded them and is that directory."""
    try:
        dist = metadata.distribution(name)
    except metadata.PackageNotFoundError:
        return None, None, "no installed distribution"
    if os.path.realpath(str(dist.locate_file(name))) != os.path.realpath(path):
        return None, None, f"not the installed distribution, which is {dist.locate_file(name)}"
    try:
        origin = json.loads(dist.read_text("direct_url.json") or "{}")
    except ValueError:
        origin = {}
    vcs = origin.get("vcs_info") or {}
    if not vcs.get("commit_id"):
        return dist.version, None, "the installation records no commit"
    where = origin.get("url", "direct_url.json")
    if vcs.get("requested_revision"):
        where += f" {vcs['requested_revision']}"
    return dist.version, vcs["commit_id"], where


def describe(path, version, commit, where):
    text = path
    text += f", version {version}" if version else ", version not recorded"
    text += f", commit {commit} ({where})" if commit else f", commit not recorded ({where})"
    return text


def kvcr_line():
    try:
        import kvcr
        from kvcr.hints import dispatcher
    except Exception as error:  # an import can fail in many ways; all of them are reported
        return f"KVCR: cannot be imported here ({type(error).__name__}: {error})"
    path = os.path.dirname(os.path.abspath(kvcr.__file__))
    direct = hasattr(dispatcher.HintDispatcher, "submit_raw")
    return (f"KVCR: {describe(path, *recorded('kvcr', path))}; "
            f"takes kv.move and kv.invalidate on its control endpoint: {'yes' if direct else 'no'}")


def vllm_line():
    # Found, not imported: importing vLLM takes seconds and loads the GPU libraries.
    try:
        spec = importlib.util.find_spec("vllm")
    except (ImportError, ValueError) as error:
        return f"vLLM: cannot be found here ({type(error).__name__}: {error})"
    if spec is None or not spec.submodule_search_locations:
        return "vLLM: cannot be found here"
    path = os.path.abspath(list(spec.submodule_search_locations)[0])
    version, commit, where = recorded("vllm", path)
    if os.environ.get("VLLM_BUILD_COMMIT"):
        commit, where = os.environ["VLLM_BUILD_COMMIT"], "VLLM_BUILD_COMMIT"
    return f"vLLM: {describe(path, version, commit, where)}"


def transport_line():
    tls = os.environ.get("UCX_TLS", "")
    devices = os.environ.get("UCX_NET_DEVICES", "")
    names = [name.strip() for name in tls.split(",") if name.strip()]
    if not names:
        kind = "UCX_TLS not set: UCX chooses the transports itself"
    elif names[0].startswith("^"):
        kind = f"UCX_TLS={tls} (a list of exclusions: UCX chooses among the other transports)"
    elif any(name.startswith(RDMA_PREFIXES) or name in RDMA_NAMES for name in names):
        kind = f"UCX_TLS={tls} (RDMA transports are in the list)"
    else:
        kind = f"UCX_TLS={tls} (no RDMA transport in the list: KV is copied between processes by the kernel)"
    return f"KV transport: {kind}; " + (f"UCX_NET_DEVICES={devices}" if devices else "UCX_NET_DEVICES not set")


if __name__ == "__main__":
    for line in (kvcr_line, vllm_line, transport_line):
        try:
            print(line())
        except Exception as error:  # report and go on: this must never stop a launcher
            print(f"{line.__name__}: could not be worked out ({type(error).__name__}: {error})")
