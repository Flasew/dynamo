#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which UCX settings carry a same-host NIXL transfer here, and how fast.

Run it where the inference workers run (inside the container or pod), with nixl_bench.py
beside it. It needs the Python that has the "nixl" package (the serving image has it):

    python3 rdma_probe.py

It copies 1 GiB between two processes several times, CPU only, and prints
  1. the copy rate with the settings as they are now,
  2. the copy rate with UCX left to its own choice (UCX_TLS=all),
  3. for every active RDMA adapter it can see, whether a transfer through it completes,
  4. the settings to use, or the advice to leave things as they are.
A setting that hangs is killed after PROBE_TIMEOUT_S seconds (default 60) and reported as
"hangs". Nothing is changed on the machine.
"""
import glob
import os
import re
import signal
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(HERE, "nixl_bench.py")
RDMA_TLS = os.environ.get("PROBE_UCX_TLS", "rc,sm,self,cuda_copy,cuda_ipc")
TIMEOUT = float(os.environ.get("PROBE_TIMEOUT_S", "60"))
BLOCKS = os.environ.get("PROBE_BLOCKS", "32")


def adapters():
    found = []
    for device in sorted(glob.glob("/sys/class/infiniband/*")):
        for port in sorted(glob.glob(device + "/ports/*")):
            try:
                state = open(port + "/state").read()
            except OSError:
                continue
            if "ACTIVE" in state:
                found.append(f"{os.path.basename(device)}:{os.path.basename(port)}")
    return found


def run(label, changes):
    """Return (outcome, GB/s). outcome: ok, hangs or failed."""
    cpus = sorted(os.sched_getaffinity(0))
    # The source gets the first run of up to 8 neighbouring CPUs it may use, the target the last CPU.
    last = cpus[0]
    for cpu in cpus[1:8]:
        if cpu != last + 1:
            break
        last = cpu
    source = f"{cpus[0]}-{last}"
    env = dict(os.environ)
    for key, value in changes.items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    command = [sys.executable, BENCH, "--label", label, "--blocks", BLOCKS, "--rounds", "3",
               "--src-cpus", source, "--dst-cpu", str(cpus[-1])]
    for attempt in range(2):
        process = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, start_new_session=True)
        try:
            output, _ = process.communicate(timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
            return "hangs", 0.0
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)  # the forked target, if it is still there
            except ProcessLookupError:
                pass
        rates = [float(x) for x in re.findall(r"round=\d+ .*?GB/s=([0-9.]+)", output)]
        if "data OK" in output and len(rates) >= 2:
            later = rates[1:]
            return "ok", sum(later) / len(later)
        if "bind" in output and attempt == 0:
            continue  # the test's own listener port was taken; once more
        reason = [line for line in output.splitlines() if "rror" in line or "Invalid" in line]
        return "failed: " + (reason[-1][-110:] if reason else "no result"), 0.0
    return "failed", 0.0


def show(name, outcome, rate):
    print(f"  {name:<44} {outcome if outcome != 'ok' else f'{rate:5.1f} GB/s'}", flush=True)


def main():
    if not os.path.exists(BENCH):
        sys.exit("nixl_bench.py has to be in the same directory")
    print(f"UCX_TLS now: {os.environ.get('UCX_TLS', '(not set: UCX chooses)')}")
    print(f"UCX_NET_DEVICES now: {os.environ.get('UCX_NET_DEVICES', '(not set)')}")
    seen = adapters()
    device_node = os.path.isdir("/dev/infiniband")
    print(f"/dev/infiniband in this container: {'yes' if device_node else 'no'}")
    print(f"active RDMA adapters visible: {', '.join(seen) if seen else 'none'}\n")

    print("Copy rate between two processes (0 means it did not complete):")
    now = run("as-is", {})
    show("settings as they are now", *now)
    default = run("ucx-default", {"UCX_TLS": "all", "UCX_NET_DEVICES": None})
    show("UCX_TLS=all, no adapter named", *default)
    working = []
    if device_node and seen:
        for adapter in seen:
            result = run("one-" + adapter, {"UCX_TLS": RDMA_TLS, "UCX_NET_DEVICES": adapter})
            show(f"{RDMA_TLS}, {adapter}", *result)
            if result[0] == "ok":
                working.append((result[1], adapter))
    working.sort(reverse=True)
    best = None
    if working:
        best = (working[0][0], working[0][1])
        if len(working) > 1:
            pair = working[0][1] + "," + working[1][1]
            result = run("pair", {"UCX_TLS": RDMA_TLS, "UCX_NET_DEVICES": pair})
            show(f"{RDMA_TLS}, {pair}", *result)
            if result[0] == "ok" and result[1] > best[0]:
                best = (result[1], pair)

    print()
    current = now[1] if now[0] == "ok" else 0.0
    if best and best[0] > 1.3 * current:
        print(f"Use these two settings for every worker ({best[0]:.1f} GB/s against {current:.1f} now):")
        print(f"  UCX_TLS={RDMA_TLS}")
        print(f"  UCX_NET_DEVICES={best[1]}")
        if default[0] == "ok" and default[1] > 0.9 * best[0]:
            print(f"UCX_TLS=all with no adapter named also works here ({default[1]:.1f} GB/s).")
        elif default[0] != "ok":
            print("Do not rely on UCX_TLS=all here: with no adapter named the transfer " + default[0] + ".")
    elif default[0] == "ok" and default[1] > 1.3 * current:
        print(f"Use UCX_TLS=all ({default[1]:.1f} GB/s against {current:.1f} now); no adapter has to be named.")
    else:
        why = "no RDMA device is visible here" if not (device_node and seen) else "no RDMA setting beat the current one"
        print(f"Leave the settings as they are: {why} ({current:.1f} GB/s).")


if __name__ == "__main__":
    main()
