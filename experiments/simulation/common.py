"""Small helpers shared by the scripts of the simulation study."""

from __future__ import annotations

import os
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "raw" / "simulation"
RESULTS_DIR = ROOT / "results" / "simulation"
OUTPUT_DIR = ROOT / "output"


def warn_unless_single_thread() -> None:
    """The timings of the study, and its bitwise reproducibility, are for one thread per task. `run_tasks` sets
    this; a script that is run on its own says so if it is not set."""
    if os.environ.get("OMP_NUM_THREADS") != "1":
        print("note: OMP_NUM_THREADS is not 1; run tasks through experiments.run_tasks, or set OMP_NUM_THREADS, "
              "OPENBLAS_NUM_THREADS and MKL_NUM_THREADS to 1, to time and reproduce them as in the study",
              file=sys.stderr, flush=True)


def cpu_model() -> str:
    """Processor name, recorded with every timing."""
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()
