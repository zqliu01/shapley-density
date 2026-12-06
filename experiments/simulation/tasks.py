"""Print the task list of the simulation study, one `python -m` argument list per line, longest tasks first.

    python -m experiments.simulation.tasks all > tasks.txt        # or: accuracy, reference, inference
    python -m experiments.run_tasks tasks.txt --workers 16

Memory. Regression MSR holds its whole design in memory: one task needs about 10 GB at n = 1600 and 24 GB at
n = 3200, far more than any other task (EASE-FO at n = 3200 needs about 5 GB, the others under 2 GB). --memory
separates these tasks, so that they can be run with fewer workers:

    python -m experiments.simulation.tasks all --memory light > light.txt
    python -m experiments.simulation.tasks all --memory heavy > heavy.txt

--only and --skip select tasks by substring.
"""

from __future__ import annotations

import argparse

from . import config as C

HEAVY_FROM = 1600          # Regression MSR is memory-heavy from this sample size on


# A task is (rough cost for the ordering, argument list, memory-heavy).
def accuracy() -> list[tuple[float, str, bool]]:
    cost = {"shape": 0.01, "permutation": 1, "stratified_svarm": 1, "ofa": 2, "ease_fo": 4, "regression_msr": 5}
    return [(n * cost[m] * (2 if g == "flow" else 1),
             f"experiments.simulation.run_accuracy --game {g} --n {n} --rep {r} --method {m}",
             m == "regression_msr" and n >= HEAVY_FROM)
            for g in C.GAMES for n in C.SAMPLE_SIZES for r in range(C.REPLICATIONS) for m in ("shape", *C.METHODS)]


def reference() -> list[tuple[float, str, bool]]:
    return [(4 * n, f"experiments.simulation.run_reference --game {g} --n {n} --rep {r} --chunk {c}", False)
            for g in C.GAMES for n in C.SAMPLE_SIZES for r in range(C.REPLICATIONS) for c in range(C.REFERENCE_CHUNKS)]


def inference() -> list[tuple[float, str, bool]]:
    blocks = range(0, C.INFERENCE_REPLICATIONS, C.INFERENCE_CHUNK)
    return [(n * (2 if g == "flow" else 0.3),
             f"experiments.simulation.run_inference --game {g} --n {n} --reps {a} {a + C.INFERENCE_CHUNK}", False)
            for g in C.GAMES for n in C.SAMPLE_SIZES for a in blocks]


STAGES = {"accuracy": accuracy, "reference": reference, "inference": inference}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=[*STAGES, "all"])
    ap.add_argument("--only", nargs="+", default=[], help="keep the tasks that contain all of these substrings")
    ap.add_argument("--skip", nargs="+", default=[], help="drop the tasks that contain all of these substrings")
    ap.add_argument("--memory", choices=["all", "light", "heavy"], default="all",
                    help="heavy: the Regression MSR tasks that need 10 GB or more; light: all the others")
    args = ap.parse_args()
    tasks = [t for s in (STAGES if args.stage == "all" else [args.stage]) for t in STAGES[s]()]
    for _, line, heavy in sorted(tasks, key=lambda t: -t[0]):
        text = line + " "
        if args.memory != "all" and heavy != (args.memory == "heavy"):
            continue
        if all(k in text for k in args.only) and not (args.skip and all(k in text for k in args.skip)):
            print(line)


if __name__ == "__main__":
    main()
