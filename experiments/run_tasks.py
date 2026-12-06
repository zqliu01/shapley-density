"""Run a list of tasks in parallel: one process per task, one thread per process.

Each line of the task file is the argument list of `python -m`, a module followed by its options. Every task of this
repository skips itself when its output exists, so an interrupted run is resumed by running the same command again.
With --pin (Linux), each worker is bound to its own CPU, which keeps the recorded timings clean; use at most as
many workers as the machine has physical cores.

    python -m experiments.simulation.tasks all > tasks.txt
    python -m experiments.run_tasks tasks.txt --workers 16 --pin        # logs go to raw/logs/tasks/
"""

from __future__ import annotations

import argparse
import os
import queue
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

SINGLE_THREAD = {k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                  "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tasks", type=Path)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--logs", type=Path, default=Path("raw/logs"))
    ap.add_argument("--pin", action="store_true", help="bind worker k to the k-th CPU available to this process")
    args = ap.parse_args()

    lines = [ln.strip() for ln in args.tasks.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    args.logs = args.logs / args.tasks.stem          # one folder per task file, so that two lists do not collide
    args.logs.mkdir(parents=True, exist_ok=True)
    cpus = sorted(os.sched_getaffinity(0)) if args.pin and hasattr(os, "sched_getaffinity") else None
    if cpus is not None and args.workers > len(cpus):
        ap.error(f"--pin with {args.workers} workers, but only {len(cpus)} CPUs are available")
    todo: queue.Queue = queue.Queue()
    for item in enumerate(lines):
        todo.put(item)
    failed: list[int] = []
    done = 0
    lock = threading.Lock()
    start = time.time()

    def worker(slot: int) -> None:
        nonlocal done
        while True:
            try:
                index, line = todo.get_nowait()
            except queue.Empty:
                return
            with open(args.logs / f"{index:05d}.log", "w") as log:
                log.write(line + "\n")
                log.flush()
                proc = subprocess.Popen([sys.executable, "-m", *shlex.split(line)], stdout=log,
                                        stderr=subprocess.STDOUT, env={**os.environ, **SINGLE_THREAD})
                if cpus is not None:
                    os.sched_setaffinity(proc.pid, {cpus[slot]})
                code = proc.wait()
            with lock:
                done += 1
                if code:
                    failed.append(index)
                print(f"[{done}/{len(lines)}] {'FAILED ' if code else ''}{line} ({time.time() - start:.0f}s)",
                      flush=True)

    threads = [threading.Thread(target=worker, args=(k,)) for k in range(args.workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f"finished {len(lines)} tasks in {time.time() - start:.0f}s; {len(failed)} failed"
          + (f": {sorted(failed)}" if failed else ""))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
