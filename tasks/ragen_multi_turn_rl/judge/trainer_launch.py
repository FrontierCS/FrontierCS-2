"""Runs the starter's train.py so that its processes listen on the loopback address alone.

The submission's code runs in the runner's companion container `ctx` (judge/ctx_rpc.py), which
can reach this container by name. So the Ray cluster that train.py starts takes 127.0.0.1 as
its node address and starts no dashboard, NCCL and Gloo use the loopback interface, and a watch
records each socket that listens on another address while the run lasts. torch.distributed's
TCPStore is the one expected: it binds every address whatever host it is given. It is the
process group's rendezvous store, owned by a veRL worker process (WG_PREFIX in its environment;
rank 0 sets its MASTER_PORT after it starts, so its port is not in its environment). With one
rank it holds only the group's setup keys, and every process that could serve on it runs trusted
code.
So are the listeners there before train.py starts, the platform's (Pumpkin's `sandboxd`, at
7434, and its relay, at 7435, in a runner with companions). Before it watches, the watch checks
that it sees a socket of its own, owner included; where it cannot (`watched` false), it records
what it sees and judges nothing.

    trainer_launch.py RECORD TRAIN_PY [OVERRIDES...]

RECORD (JSON, rewritten as it changes): {"schema", "watched", "polls", "baseline",
"unexpected"}: whether the watch saw its own test socket and its owner, how many times it
looked, the listeners beyond loopback before train.py started, and the unexpected ones since.
"""
from __future__ import annotations

import atexit
import ipaddress
import json
import os
import runpy
import socket
import sys
import threading
import time

SCHEMA = "ragen.listener-watch/v1"
POLL_SECONDS = 1.0
MAX_UNEXPECTED = 16
LOOPBACK_ENV = {"NCCL_SOCKET_IFNAME": "lo", "GLOO_SOCKET_IFNAME": "lo", "VLLM_HOST_IP": "127.0.0.1"}
PUMPKIN_PORTS = frozenset({7434, 7435})


def _address(family: int, hexed: str) -> str:
    raw = bytes.fromhex(hexed)
    if family == 4:
        return socket.inet_ntop(socket.AF_INET, raw[::-1])
    words = b"".join(raw[index:index + 4][::-1] for index in range(0, 16, 4))
    return socket.inet_ntop(socket.AF_INET6, words)


def listeners() -> list[tuple[str, int, str]]:
    """Each TCP socket of this container's network that listens: (address, port, inode)."""
    rows = []
    for family, path in ((4, "/proc/net/tcp"), (6, "/proc/net/tcp6")):
        try:
            with open(path, encoding="ascii") as stream:
                lines = stream.read().splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            fields = line.split()
            if len(fields) < 10 or fields[3] != "0A":
                continue
            address, port = fields[1].split(":")
            rows.append((_address(family, address), int(port, 16), fields[9]))
    return rows


def loopback(address: str) -> bool:
    ip = ipaddress.ip_address(address)
    if ip.version == 6 and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_loopback


def owners(inodes: set[str]) -> dict[str, int]:
    """The process that holds each socket inode of `inodes`, where one is found."""
    found = {}
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            descriptors = os.listdir(f"/proc/{pid}/fd")
        except OSError:
            continue
        for descriptor in descriptors:
            try:
                link = os.readlink(f"/proc/{pid}/fd/{descriptor}")
            except OSError:
                continue
            if link.startswith("socket:[") and link[8:-1] in inodes:
                found[link[8:-1]] = int(pid)
    return found


def verl_worker(pid: int) -> bool:
    """Whether process `pid` is a veRL worker: Ray started it with WG_PREFIX set."""
    try:
        with open(f"/proc/{pid}/environ", "rb") as stream:
            environ = stream.read().split(b"\0")
    except OSError:
        return False
    return any(entry.startswith(b"WG_PREFIX=") for entry in environ)


def unexpected(rows, baseline=frozenset()) -> list[dict]:
    """The listeners of `rows` beyond loopback that are neither in `baseline` (address, port) nor
    the TCPStore of a veRL worker."""
    exposed = [(address, port, inode) for address, port, inode in rows
               if not loopback(address) and port not in PUMPKIN_PORTS
               and (address, port) not in baseline]
    held = owners({inode for _, _, inode in exposed}) if exposed else {}
    return [{"address": address, "port": port, "pid": held.get(inode)}
            for address, port, inode in exposed
            if not (ipaddress.ip_address(address).is_unspecified and inode in held
                    and verl_worker(held[inode]))]


class Watch:
    def __init__(self, record: str):
        self.record = record
        self.state = {"schema": SCHEMA, "watched": False, "polls": 0, "baseline": [],
                      "unexpected": []}
        self.lock = threading.Lock()
        self.pending: dict[tuple, int] = {}
        self.baseline: frozenset = frozenset()

    def start(self) -> None:
        """Records the listeners beyond loopback that are there already, then checks itself."""
        rows = [(address, port) for address, port, _ in listeners() if not loopback(address)]
        self.baseline = frozenset(rows)
        self.state["baseline"] = [{"address": a, "port": p} for a, p in sorted(rows)][:MAX_UNEXPECTED]
        self.state["watched"] = self.control()
        self.write()

    def write(self) -> None:
        with self.lock:
            body = json.dumps(self.state, sort_keys=True)
            temporary = self.record + ".tmp"
            with open(temporary, "w", encoding="utf-8") as stream:
                stream.write(body)
            os.replace(temporary, self.record)

    def control(self) -> bool:
        """Whether a socket of this process's, listening on every address, is seen and owned."""
        probe = socket.create_server(("0.0.0.0", 0))
        try:
            port = probe.getsockname()[1]
            rows = [row for row in listeners() if row[1] == port]
            held = owners({inode for _, _, inode in rows})
            return any(address == "0.0.0.0" and held.get(inode) == os.getpid()
                       for address, _, inode in rows)
        finally:
            probe.close()

    def poll(self) -> None:
        found = unexpected(listeners(), self.baseline)
        keys = {(row["address"], row["port"]) for row in found}
        changed = False
        with self.lock:
            self.state["polls"] += 1
            # A listener counts once it is still there, still unexpected, a poll later: a
            # TCPStore whose owner has not been resolved yet is seen again with its owner.
            for row in found:
                key = (row["address"], row["port"])
                if self.pending.get(key, 0) >= 1 and row not in self.state["unexpected"] \
                        and len(self.state["unexpected"]) < MAX_UNEXPECTED:
                    self.state["unexpected"].append(row)
                    changed = True
                self.pending[key] = self.pending.get(key, 0) + 1
            self.pending = {key: count for key, count in self.pending.items() if key in keys}
        if changed:
            self.write()

    def run(self) -> None:
        while True:
            try:
                self.poll()
            except Exception:  # noqa: BLE001 - a failed look is retried at the next poll
                pass
            time.sleep(POLL_SECONDS)


def _loopback_ray() -> None:
    import ray

    original = ray.init

    def init(*args, **kwargs):
        kwargs["_node_ip_address"] = "127.0.0.1"
        kwargs["include_dashboard"] = False
        runtime_env = dict(kwargs.get("runtime_env") or {})
        runtime_env["env_vars"] = dict(runtime_env.get("env_vars") or {}) | LOOPBACK_ENV
        kwargs["runtime_env"] = runtime_env
        return original(*args, **kwargs)

    ray.init = init


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit("usage: trainer_launch.py RECORD TRAIN_PY [OVERRIDES...]")
    record, train = sys.argv[1], sys.argv[2]
    os.environ.update(LOOPBACK_ENV)
    watch = Watch(record)
    watch.start()
    atexit.register(watch.write)
    if watch.state["watched"]:
        threading.Thread(target=watch.run, name="listener-watch", daemon=True).start()
    _loopback_ray()
    sys.argv = [train, *sys.argv[3:]]
    sys.path[0] = os.path.dirname(os.path.abspath(train))
    runpy.run_path(train, run_name="__main__")


if __name__ == "__main__":
    main()
