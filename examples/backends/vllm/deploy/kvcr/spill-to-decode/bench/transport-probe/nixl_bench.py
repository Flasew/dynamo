# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bare NIXL transfer benchmark that posts transfers the way KVCR's progress thread does.

No vLLM, no GPU. The parent process is the SOURCE (it writes, like KVCR's source), a forked
child is the TARGET (it only registers memory and waits, like KVCR's destination). With
--loopback the source writes into a second region of its own (KVCR's deposit and promotion).

The agent is created exactly as kvcr/runtime/progress.py does:
    nixl_agent_config(num_threads=4, capture_telemetry=True, enable_listen_thread=True,
                      listen_port=<port>, backends=["UCX"])
unless --backend-params is given, in which case the UCX backend is created by hand with those
parameters (num_threads, num_workers, split_batch_size, ...).

One "transfer" is one make_prepped_xfer("WRITE") over --blocks descriptors of --block-mb MiB,
posted with agent.transfer() and polled with check_xfer_state() every 1 ms (KVCR's idle wait).
--concurrent K posts K transfers (each blocks/K descriptors) before polling any of them.

Prints, per round: wall seconds from just before transfer() to DONE observed, the time spent
inside transfer() (post), NIXL's own telemetry (postDuration, xferDuration, totalBytes), GB/s.
"""

import argparse
import ctypes
import json
import mmap
import os
import resource
import socket
import sys
import time

import numpy as np

MADV_HUGEPAGE, MADV_POPULATE_WRITE = 14, 23
libc = ctypes.CDLL(None, use_errno=True)


def bind_node(addr: int, length: int, node: int) -> None:
    if node < 0:
        return
    mask = (ctypes.c_ulong * 4)()
    mask[node // 64] = 1 << (node % 64)
    libc.syscall.restype = ctypes.c_long
    rc = libc.syscall(ctypes.c_long(237), ctypes.c_void_p(addr), ctypes.c_size_t(length),
                      ctypes.c_int(2), mask, ctypes.c_ulong(257), ctypes.c_uint(0))  # mbind, MPOL_BIND
    if rc:
        raise OSError(ctypes.get_errno(), "mbind")


def make_region(kind: str, length: int, *, thp: bool, state: str, node: int):
    """Return (mmap object, address). kind: anonshared (KVCR pool), shm (vLLM host tier), anon."""
    if kind == "anonshared":
        m = mmap.mmap(-1, length)  # MAP_SHARED | MAP_ANONYMOUS, as the vLLM adapter allocates the pool
    elif kind == "shm":
        fd = os.memfd_create("nixl-bench")
        os.ftruncate(fd, length)
        m = mmap.mmap(fd, length, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
        os.close(fd)
    elif kind == "anon":
        m = mmap.mmap(-1, length, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    else:
        raise ValueError(kind)
    addr = ctypes.addressof(ctypes.c_char.from_buffer(m))
    if thp:
        try:
            m.madvise(MADV_HUGEPAGE)
        except OSError as error:
            print(f"# MADV_HUGEPAGE refused for {kind}: {error}", flush=True)
    bind_node(addr, length, node)
    if state == "populate":
        m.madvise(MADV_POPULATE_WRITE)
    elif state == "written":
        np.frombuffer(m, dtype=np.uint64)[:] = 7
    return m, addr


def make_agent(name: str, args, port: int):
    from nixl._api import nixl_agent, nixl_agent_config

    if args.backend_params is None:
        return nixl_agent(name, nixl_agent_config(num_threads=args.num_threads, capture_telemetry=True,
                                                  enable_listen_thread=True, listen_port=port, backends=["UCX"]))
    agent = nixl_agent(name, nixl_agent_config(capture_telemetry=True, enable_listen_thread=True,
                                               listen_port=port, backends=[]))
    params = dict(item.split("=", 1) for item in args.backend_params.split(",") if item)
    agent.create_backend("UCX", params)
    print(f"# UCX backend params in effect: {agent.get_backend_params('UCX')}", flush=True)
    return agent


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def target(args, to_parent: int, from_parent: int) -> None:
    os.sched_setaffinity(0, {args.dst_cpu})
    size, count = args.block_mb << 20, args.blocks
    region, addr = make_region(args.dst_kind, size * count, thp=args.dst_thp, state=args.dst_state, node=args.dst_node)
    agent = make_agent("bench-target", args, free_port())
    reg = agent.register_memory([(addr, size * count, 0, "")], mem_type="DRAM")
    md = agent.get_agent_metadata()
    os.write(to_parent, json.dumps({"addr": addr, "md": md.hex()}).encode() + b"\n")
    notifs = 0
    buf = b""
    while True:  # KVCR's destination progress thread: poll notifications, 1 ms idle wait
        notifs += sum(len(v) for v in agent.get_new_notifs().values())
        try:
            buf += os.read(from_parent, 64)
        except BlockingIOError:
            pass
        if b"bye" in buf:
            break
        time.sleep(0.001)
    view = np.frombuffer(region, dtype=np.uint64)
    check = int(view[:: (size // 8)].sum() & 0xFFFFFFFF)
    os.write(to_parent, json.dumps({"notifs": notifs, "check": check,
                                    "minflt": resource.getrusage(resource.RUSAGE_SELF).ru_minflt}).encode() + b"\n")
    del view
    agent.deregister_memory(reg)
    os._exit(0)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--label", default="")
    p.add_argument("--loopback", action="store_true")
    p.add_argument("--blocks", type=int, default=128)
    p.add_argument("--block-mb", type=int, default=32)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--concurrent", type=int, default=1)
    p.add_argument("--layout", default="contiguous", choices=("contiguous", "scattered"),
                   help="scattered: destination blocks in a fixed pseudo-random order, so NIXL cannot merge neighbours")
    p.add_argument("--skip-merge", action="store_true", help="make_prepped_xfer(skip_desc_merge=True)")
    p.add_argument("--num-threads", type=int, default=4)
    p.add_argument("--backend-params", default=None)
    p.add_argument("--src-kind", default="shm")
    p.add_argument("--dst-kind", default="shm")
    p.add_argument("--dst-state", default="populate", choices=("populate", "fresh", "written"))
    p.add_argument("--src-thp", action="store_true")
    p.add_argument("--dst-thp", action="store_true")
    p.add_argument("--src-node", type=int, default=-1)
    p.add_argument("--dst-node", type=int, default=-1)
    # The source's cores, as one number or a range ("8" or "8-15"), and the target's core.
    # Default: the first and the last core this process may run on.
    allowed = sorted(os.sched_getaffinity(0))
    p.add_argument("--src-cpus", default=str(allowed[0]))
    p.add_argument("--dst-cpu", type=int, default=allowed[-1])
    args = p.parse_args()

    lo, _, hi = args.src_cpus.partition("-")
    src_cpus = set(range(int(lo), int(hi or lo) + 1))
    size, count = args.block_mb << 20, args.blocks
    total = size * count

    child = None
    if not args.loopback:
        c2p_r, c2p_w = os.pipe()
        p2c_r, p2c_w = os.pipe()
        os.set_blocking(p2c_r, False)
        child = os.fork()
        if child == 0:
            try:
                target(args, c2p_w, p2c_r)
            finally:
                os._exit(1)
        info = json.loads(os.read(c2p_r, 1 << 20).split(b"\n")[0])

    os.sched_setaffinity(0, src_cpus)
    src, src_addr = make_region(args.src_kind, total, thp=args.src_thp, state="fresh", node=args.src_node)
    np.frombuffer(src, dtype=np.uint64)[:] = np.arange(total // 8, dtype=np.uint64)  # touch the source
    agent = make_agent("bench-source", args, free_port())
    regs = [agent.register_memory([(src_addr, total, 0, "")], mem_type="DRAM")]
    local = agent.prep_xfer_dlist("", np.array([(src_addr, size, 0, size, count)], dtype=np.uint64),
                                  mem_type="DRAM", backends=["UCX"])
    if args.loopback:
        dst, dst_addr = make_region(args.dst_kind, total, thp=args.dst_thp, state=args.dst_state, node=args.dst_node)
        regs.append(agent.register_memory([(dst_addr, total, 0, "")], mem_type="DRAM"))
        remote_name = "bench-source"
    else:
        dst_addr = info["addr"]
        remote_name = agent.add_remote_agent(bytes.fromhex(info["md"]))
        if isinstance(remote_name, bytes):
            remote_name = remote_name.decode()
    remote = agent.prep_xfer_dlist(remote_name, np.array([(dst_addr, size, 0, size, count)], dtype=np.uint64),
                                   mem_type="DRAM", backends=["UCX"])

    print(f"# {args.label} loopback={args.loopback} blocks={count} block_mb={args.block_mb} concurrent={args.concurrent} "
          f"layout={args.layout} skip_merge={args.skip_merge} num_threads={args.num_threads} backend_params={args.backend_params} src={args.src_kind} dst={args.dst_kind} "
          f"dst_state={args.dst_state} dst_thp={args.dst_thp} src_node={args.src_node} dst_node={args.dst_node} "
          f"src_cpus={args.src_cpus} UCX_TLS={os.environ.get('UCX_TLS')}", flush=True)
    per = count // args.concurrent
    for r in range(args.rounds):
        ru0 = resource.getrusage(resource.RUSAGE_SELF)
        handles = []
        for k in range(args.concurrent):
            idx = list(range(k * per, (k + 1) * per))
            ridx = idx if args.layout == "contiguous" else [k * per + (i * 37 + 11) % per for i in range(per)]
            handles.append(agent.make_prepped_xfer("WRITE", local, idx, remote, ridx, notif_msg=b"KVCR:x", backends=["UCX"],
                                                   skip_desc_merge=args.skip_merge))
        t0 = time.perf_counter()
        states = [agent.transfer(h) for h in handles]
        t_post = time.perf_counter() - t0
        polls = 0
        while any(s != "DONE" for s in states):
            if any(s == "ERR" for s in states):
                raise RuntimeError("transfer failed")
            time.sleep(0.001)
            states = [s if s == "DONE" else agent.check_xfer_state(h) for s, h in zip(states, handles)]
            polls += 1
        wall = time.perf_counter() - t0
        ru1 = resource.getrusage(resource.RUSAGE_SELF)
        tel = [agent.get_xfer_telemetry(h) for h in handles]
        for h in handles:
            agent.release_xfer_handle(h)
        nbytes = sum(t.totalBytes for t in tel)
        print(f"{args.label} round={r + 1} wall_s={wall:.4f} post_s={t_post:.4f} polls={polls} GB/s={nbytes / wall / 1e9:.2f} "
              f"nixl_post_s={sum(t.postDuration for t in tel) / 1e6:.4f} nixl_xfer_s={max(t.xferDuration for t in tel) / 1e6:.4f} "
              f"bytes={nbytes} descs={sum(t.descCount for t in tel)} user_s={ru1.ru_utime - ru0.ru_utime:.3f} sys_s={ru1.ru_stime - ru0.ru_stime:.3f} "
              f"minflt={ru1.ru_minflt - ru0.ru_minflt}", flush=True)
    # Per-thread CPU time of the source process: shows which thread copied and which ones spin.
    threads = []
    for tid in os.listdir("/proc/self/task"):
        try:
            f = open(f"/proc/self/task/{tid}/stat").read()
        except OSError:
            continue
        name = f[f.index("(") + 1:f.rindex(")")]
        rest = f[f.rindex(")") + 2:].split()
        threads.append((name, int(rest[11]) / 100, int(rest[12]) / 100))  # utime, stime in seconds
    threads.sort(key=lambda t: -(t[1] + t[2]))
    print("# source threads (name user_s sys_s): " + "; ".join(f"{n} {u:.2f} {s:.2f}" for n, u, s in threads if u + s >= 0.05)
          + f"; total threads={len(threads)}", flush=True)
    if child is not None:
        time.sleep(0.05)
        os.write(p2c_w, b"bye")
        done = json.loads(os.read(c2p_r, 1 << 20).split(b"\n")[0])
        want = int(np.frombuffer(src, dtype=np.uint64)[:: (size // 8)].sum() & 0xFFFFFFFF)
        print(f"# target saw {done['notifs']} notifications, target minflt={done['minflt']}, "
              f"data {'OK' if done['check'] == want else 'MISMATCH'}", flush=True)
        os.waitpid(child, 0)
    sys.stdout.flush()
    os._exit(0)  # skip NIXL teardown: the numbers are out


if __name__ == "__main__":
    main()
