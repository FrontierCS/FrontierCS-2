"""The CPU time of a process the judge started with isolate.start, read from outside it.

The judge reads the process's CPU clock (clock_gettime on the clock of its pid: the kernel's sum of
its run time, in nanoseconds) while the process waits for its next input, so nothing the process
does can change the reading. A process run with syscalls="strict" has no other thread or child to
do work the clock leaves out.
"""
from __future__ import annotations

import os
import time


def _children(pid: int) -> list[int]:
    try:
        with open(f"/proc/{pid}/task/{pid}/children") as children:
            return [int(p) for p in children.read().split()]
    except OSError:  # a kernel without the children file: the parent field of every process
        found = []
        for entry in os.listdir("/proc"):
            if entry.isdigit():
                try:
                    with open(f"/proc/{entry}/stat", "rb") as stat:
                        if int(stat.read().rsplit(b")", 1)[1].split()[1]) == pid:
                            found.append(int(entry))
                except (OSError, ValueError, IndexError):
                    pass
        return found


def command_of(launcher: int, executable: str, deadline: float) -> int | None:
    """The pid of the command that an isolate launcher (pid `launcher`) started, once it runs
    `executable` (read from /proc/<pid>/exe, which the command cannot change): a child of the
    launcher, or with the userns backend a child of its namespace's init. None if none is found
    by `deadline`, or the launcher ends first."""
    while time.monotonic() < deadline and os.path.exists(f"/proc/{launcher}"):
        level = _children(launcher)
        for _ in range(2):
            for pid in level:
                try:
                    if os.path.basename(os.readlink(f"/proc/{pid}/exe")) == executable:
                        return pid
                except OSError:
                    pass
            level = [c for pid in level for c in _children(pid)]
        time.sleep(0.0005)
    return None


def _state(pid: int) -> bytes:
    with open(f"/proc/{pid}/stat", "rb") as stat:
        return stat.read().rsplit(b")", 1)[1].split()[0]


def cpu_seconds_waiting(pid: int, settle: float = 1.0) -> float:
    """The CPU seconds process `pid` has used, read once it sleeps (waits for its next input), or
    after `settle` seconds if it does not."""
    end = time.monotonic() + settle
    while time.monotonic() < end and _state(pid) != b"S":
        time.sleep(0.0001)
    try:
        return time.clock_gettime_ns(((~pid) << 3) | 2) / 1e9  # the process's CPUCLOCK_SCHED
    except OSError:
        with open(f"/proc/{pid}/schedstat") as stat:  # the same sum, where the clock is refused
            return int(stat.read().split()[0]) / 1e9
