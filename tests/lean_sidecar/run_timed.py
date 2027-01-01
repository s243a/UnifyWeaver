"""Run one isolated checker command, recording child max RSS on Linux."""
import os
import resource
import signal
import subprocess
import sys
import time
from pathlib import Path

duration, receipt, *cmd = sys.argv[1:]
start = time.monotonic()
p = subprocess.Popen(cmd, start_new_session=True)
try:
    result = p.wait(timeout=float(duration))
except subprocess.TimeoutExpired:
    os.killpg(p.pid, signal.SIGTERM)
    try:
        p.wait(timeout=2)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()
    result = 124
usage = resource.getrusage(resource.RUSAGE_CHILDREN)
Path(receipt).write_text(f'elapsed_s={time.monotonic()-start:.4f} maxrss_kib={usage.ru_maxrss} exit={result}\n')
sys.exit(result if result >= 0 else 128 - result)
