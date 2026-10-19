"""Per-worker Python stack sampling with bounded diagnostic shutdown."""

import math
import sys
import traceback
from contextlib import contextmanager
from pathlib import Path
from threading import Event, Thread


@contextmanager
def worker_stacks(work, interval=60):
    """Sample Python threads without the native faulthandler timer.

    Native timer cancellation hung after a completed game on Python 3.13.
    This sampler owns its file and is daemonized: even a stalled diagnostic
    write cannot indefinitely prevent the caller from returning its result.
    Python sampling requires the GIL; it cannot diagnose every native hang.
    """
    if not isinstance(interval, (int, float)) or not math.isfinite(interval) or interval <= 0:
        raise ValueError("interval must be positive and finite")
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    stop = Event()

    def sample():
        with (work / "worker_stacks.log").open("a") as output:
            while not stop.wait(interval):
                output.write(f"Python stack sample after {interval} seconds:\n")
                frames = sys._current_frames()
                try:
                    for ident, frame in frames.items():
                        output.write(f"Thread {ident}:\n")
                        traceback.print_stack(frame, file=output)
                    output.flush()
                finally:
                    frames.clear()

    thread = Thread(target=sample, name="dominions-stack-sampler", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=1.0)
