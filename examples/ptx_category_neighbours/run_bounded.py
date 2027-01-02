#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Run one command under a limit on memory and time, and keep what it said. Linux.

    python3 run_bounded.py --gb 8 --minutes 90 --log run.log -- python3 script.py ...

Twice a second it adds up the memory held (RSS) by the command and everything it started, and stops them
all when that is over the limit, when too little is free on the machine, or when the time is up. It is a sampled limit and not a wall:
a jump between two looks can pass it for half a second. (A limit on address space would stop torch, which
reserves far more than it uses.) The log is kept whatever happens, and ends with the exit code and the peak."""

import argparse
import os
import signal
import subprocess
import sys
import time

PAGE = os.sysconf("SC_PAGE_SIZE")


def held(group):
    """Bytes held by the processes of a session, and how many there are."""
    total = many = 0
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            with open(f"/proc/{pid}/stat") as fh:
                if int(fh.read().rsplit(")", 1)[1].split()[3]) != group:      # the session
                    continue
            with open(f"/proc/{pid}/statm") as fh:
                total, many = total + int(fh.read().split()[1]) * PAGE, many + 1
        except (OSError, IndexError):
            continue                                                          # it has just ended
    return total, many


def free():
    with open("/proc/meminfo") as fh:
        return next(int(line.split()[1]) * 1024 for line in fh if line.startswith("MemAvailable"))


def run(command, log, most, seconds, reserve=0, look=0.5):
    """(exit code, why it was stopped or None, most bytes seen)."""
    start, peak, why = time.monotonic(), 0, None
    with open(log, "xb") as out:
        job = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        try:
            while job.poll() is None:
                now, _ = held(job.pid)
                peak = max(peak, now)
                why = ("memory" if now > most else "too little memory free" if free() < reserve else
                       "time" if time.monotonic() - start > seconds else None)
                if why:
                    break
                time.sleep(look)
        finally:                                                              # also when this script is stopped
            for sig in (signal.SIGTERM, signal.SIGKILL):
                if held(job.pid)[1]:
                    try:
                        os.killpg(job.pid, sig)
                    except ProcessLookupError:
                        break
                    until = time.monotonic() + 5
                    while time.monotonic() < until and job.poll() is None:
                        time.sleep(0.05)
        code = job.wait()
        out.write(f"\n[run_bounded] exit {code}, stopped for: {why}, {time.monotonic() - start:.0f} s, "
                  f"peak {peak / 2**20:.0f} MB\n".encode())
    return code, why, peak


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gb", type=float, required=True)
    ap.add_argument("--minutes", type=float, required=True)
    ap.add_argument("--reserve-gb", type=float, default=1.0, help="stop when less than this is free on the machine")
    ap.add_argument("--log", required=True, help="must not be there yet")
    ap.add_argument("command", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    command = a.command[1:] if a.command[:1] == ["--"] else a.command
    code, why, _ = run(command, a.log, a.gb * 2**30, a.minutes * 60, a.reserve_gb * 2**30)
    sys.exit(124 if why else code)


if __name__ == "__main__":
    main()
