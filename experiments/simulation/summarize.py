"""Reduce the raw outputs of the simulation study to the tables behind the displays.

Reads raw/simulation/{accuracy,reference,inference} and writes to results/simulation:

  accuracy.csv           one row per game, n, sample, method and budget: the root mean squared error over the sample
                         points against the exact Shapley density, the same divided by the population standard
                         deviation of the density (rRMSE), the wall-clock seconds and the number of utility
                         evaluations. Methods: shape, the five Monte Carlo estimators, and reference (the
                         high-budget permutation estimate, whose row also carries the error with its own Monte Carlo
                         variance subtracted).
  accuracy_summary.csv   the same pooled over samples (root mean square of the errors, median of the seconds), with
                         the median over samples of the rRMSE (rrmse_median), the 10% and 90% quantiles over samples
                         of the rRMSE and of the seconds (columns ending in _q10 and _q90), and with two rows per
                         budget that select one of the five estimators, named in selected_method: best_mc, the
                         smallest median error, and fastest_mc, the smallest median time among the estimators that
                         can run with that budget.
  inference.csv          bias, standard deviation, average standard error and coverage of the 95% Wald intervals at
                         the fixed points.
  illustration.json      the exact density of the two-dimensional PRM game and one sample, for the density map.
  numbers.json           the numbers quoted in the text, and the code versions recorded in the raw outputs.

The summary is written only if every output of the study is present and complete (a Monte Carlo output holds all
budgets of the design, a reference chunk its share of the permutations, an inference output its replications) and
the outputs of every cell (a game, a sample size and, in the accuracy stage, an estimator) come from one version of
the code; --allow-partial summarizes what exists and lists what is missing. Different cells may come from different
versions, which numbers.json records.

Usage, from the repository root:
    python -m experiments.simulation.summarize
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import config as C
from .common import RAW_DIR, RESULTS_DIR


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


class Inputs:
    """Opens the raw outputs and keeps track of the missing ones and of the code versions that produced them."""

    def __init__(self) -> None:
        self.missing: list[str] = []
        self.versions: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))   # stage, version: cells

    def load(self, path: Path, stage: str, cell: str):
        if not path.exists():
            self.missing.append(str(path))
            return None
        z = np.load(path)
        self.versions[stage][str(z["code_version"])].add(cell)
        return z

    def mixed_cells(self) -> list[str]:
        """The cells whose outputs come from more than one version of the code."""
        seen = defaultdict(set)
        for stage, by_version in self.versions.items():
            for version, cells in by_version.items():
                for c in cells:
                    seen[f"{stage}, {c}"].add(version)
        return sorted(c for c, versions in seen.items() if len(versions) > 1)

    def record(self) -> dict:
        """For numbers.json: the versions of each stage, and the cells of each version where a stage has several."""
        out = {"code_versions": {stage: sorted(by_version) for stage, by_version in sorted(self.versions.items())}}
        several = {stage: {version: sorted(cells) for version, cells in sorted(by_version.items())}
                   for stage, by_version in sorted(self.versions.items()) if len(by_version) > 1}
        if several:
            out["cells_of_each_code_version"] = several
        return out


def accuracy(raw: Path, st, truth_coef: dict, sd: dict, inputs: Inputs) -> list[dict]:
    rows = []
    for game in C.GAMES:
        for n in C.SAMPLE_SIZES:
            for rep in range(C.REPLICATIONS):
                truth = None
                for method in ("shape", *C.METHODS):
                    path = raw / "accuracy" / game / f"n{n}_rep{rep}_{method}.npz"
                    z = inputs.load(path, "accuracy", f"{game}, n = {n}, {method}")
                    if z is None:
                        continue
                    if truth is None:
                        truth = st.evaluate(truth_coef[game], C.sample(st, n, rep))
                    base = {"game": game, "n": n, "rep": rep, "cpu": str(z["cpu"])}
                    if method == "shape":
                        e = float(np.sqrt(np.mean((z["estimate"] - truth) ** 2)))
                        rows.append({**base, "method": "shape", "budget_mult": "", "evaluations": "", "rmse": e,
                                     "rrmse": e / sd[game], "seconds": float(z["seconds"]),
                                     "seconds_repeated": float(z["seconds_repeated"]),
                                     "seconds_with_se": float(z["seconds_with_se"])})
                        continue
                    if not np.array_equal(z["budget_mult"], np.asarray(C.BUDGETS, dtype=float)):
                        inputs.missing.append(f"{path} (holds the budgets {z['budget_mult'].tolist()}, "
                                              f"not {list(C.BUDGETS)})")
                    for k, mult in enumerate(z["budget_mult"]):
                        est = z["estimate"][k]
                        if not np.all(np.isfinite(est)):
                            if int(z["queries"][k]) == 0:         # Stratified SVARM below its warm-up budget
                                continue
                            raise ValueError(f"{method}, {game}, n = {n}, sample {rep}, budget {float(mult):g} n: "
                                             "the estimate is not finite")
                        e = float(np.sqrt(np.mean((est - truth) ** 2)))
                        rows.append({**base, "method": method, "budget_mult": float(mult),
                                     "evaluations": int(z["queries"][k]), "rmse": e, "rrmse": e / sd[game],
                                     "seconds": float(z["seconds"][k])})
                # high-budget reference: merge the chunks of this sample
                paths = [raw / "reference" / game / f"n{n}_rep{rep}_chunk{c}.npz" for c in range(C.REFERENCE_CHUNKS)]
                zs = [inputs.load(path, "reference", f"{game}, n = {n}") for path in paths]
                for path, z in zip(paths, zs):
                    if z is not None and int(z["counts"].sum()) != C.REFERENCE_PERMUTATIONS // C.REFERENCE_CHUNKS:
                        inputs.missing.append(f"{path} (holds {int(z['counts'].sum())} permutations, not "
                                              f"{C.REFERENCE_PERMUTATIONS // C.REFERENCE_CHUNKS})")
                if all(z is not None for z in zs):
                    if truth is None:
                        truth = st.evaluate(truth_coef[game], C.sample(st, n, rep))
                    S, cnt = sum(z["sums"] for z in zs), sum(z["counts"] for z in zs)
                    ref = n * S.sum(0) / cnt.sum()
                    halves = n * S / cnt[:, None]
                    var = (halves[0] - halves[1]) ** 2 / 4 * (4 * cnt[0] * cnt[1] / cnt.sum() ** 2)
                    mse = float(np.mean((ref - truth) ** 2))
                    rows.append({"game": game, "n": n, "rep": rep, "cpu": str(zs[0]["cpu"]), "method": "reference",
                                 "budget_mult": "", "evaluations": int(cnt.sum()) * (n + 1), "rmse": np.sqrt(mse),
                                 "rrmse": np.sqrt(mse) / sd[game], "seconds": float(sum(z["seconds"] for z in zs)),
                                 "permutations": int(cnt.sum()),
                                 "rrmse_variance_corrected": np.sqrt(max(mse - var.mean(), 0.0)) / sd[game]})
    return rows


def pool(rows: list[dict], sd: dict) -> list[dict]:
    """Pools over samples: root mean square of the errors, median of the seconds, and the median and the
    quantiles C.BAR_QUANTILES of the per-sample rRMSE and seconds."""
    cells = defaultdict(list)
    for r in rows:
        cells[(r["game"], r["n"], r["method"], r["budget_mult"])].append(r)
    out = []
    for (game, n, method, mult), rs in cells.items():
        row = {"game": game, "n": n, "method": method, "budget_mult": mult, "samples": len(rs),
               "rrmse": float(np.sqrt(np.mean([r["rmse"] ** 2 for r in rs])) / sd[game]),
               "seconds": float(np.median([r["seconds"] for r in rs])),
               "evaluations": "" if rs[0]["evaluations"] == "" else float(np.median([r["evaluations"] for r in rs]))}
        row["rrmse_median"] = float(np.median([r["rrmse"] for r in rs]))
        for key in ("rrmse", "seconds"):
            for q, value in zip(C.BAR_QUANTILES, np.quantile([r[key] for r in rs], C.BAR_QUANTILES)):
                row[f"{key}_q{round(100 * q)}"] = float(value)
        if method == "shape":
            for key in ("seconds_repeated", "seconds_with_se"):
                row[key] = float(np.median([r[key] for r in rs]))
        if method == "reference":
            row["rrmse_variance_corrected"] = float(np.sqrt(np.mean(
                [(r["rrmse_variance_corrected"] * sd[game]) ** 2 for r in rs])) / sd[game])
        out.append(row)
    # at each budget, on the same samples: the estimator with the smallest median error over the five, and the one
    # with the smallest median time among those that can run with the budget
    for game in C.GAMES:
        for n in C.SAMPLE_SIZES:
            for mult in C.BUDGETS:
                cand = [r for r in out if (r["game"], r["n"], r["budget_mult"]) == (game, n, float(mult))
                        and r["method"] in C.METHODS and r["samples"] == C.REPLICATIONS]
                if cand:
                    best = min(cand, key=lambda r: r["rrmse_median"])
                    fastest = min(cand, key=lambda r: r["seconds"])
                    out.append({**best, "method": "best_mc", "selected_method": best["method"]})
                    out.append({**fastest, "method": "fastest_mc", "selected_method": fastest["method"]})
    order = {m: k for k, m in enumerate(("shape", "reference", "best_mc", "fastest_mc", *C.METHODS))}
    return sorted(out, key=lambda r: (r["game"], r["n"], order[r["method"]], r["budget_mult"] or 0))


def inference(raw: Path, st, truth_coef: dict, inputs: Inputs) -> list[dict]:
    Z = C.fixed_points(st)
    rows = []
    for game in C.GAMES:
        truth = st.evaluate(truth_coef[game], Z)
        for n in C.SAMPLE_SIZES:
            blocks = range(0, C.INFERENCE_REPLICATIONS, C.INFERENCE_CHUNK)
            paths = [raw / "inference" / game / f"n{n}_reps{a}-{a + C.INFERENCE_CHUNK}.npz" for a in blocks]
            zs = [inputs.load(path, "inference", f"{game}, n = {n}") for path in paths]
            for path, a, z in zip(paths, blocks, zs):
                if z is not None and not np.array_equal(z["reps"], np.arange(a, a + C.INFERENCE_CHUNK)):
                    inputs.missing.append(f"{path} (does not hold the replications {a} to {a + C.INFERENCE_CHUNK - 1})")
            zs = [z for z in zs if z is not None]
            if not zs:
                continue
            reps = np.concatenate([z["reps"] for z in zs])
            est, se = np.concatenate([z["estimate"] for z in zs]), np.concatenate([z["se"] for z in zs])
            cover = np.abs(est - truth) <= C.Z95 * se
            for k, (name, _, _) in enumerate(C.FIXED_POINTS):
                rows.append({"game": game, "n": n, "point": name, "truth": float(truth[k]),
                             "bias": float(est[:, k].mean() - truth[k]), "sd": float(est[:, k].std(ddof=1)),
                             "avg_se": float(se[:, k].mean()), "coverage": float(cover[:, k].mean()),
                             "replications": len(reps)})
    return rows


def illustration() -> dict:
    cfg = C.ILLUSTRATION
    st = C.setting(cfg["dimension"])
    c0, K = st.truth(C.GAMES["erm"])
    X = C.sample(st, cfg["n"], cfg["rep"])
    negative = float(np.mean(st.evaluate((c0, K), st.sample(400_000, np.random.default_rng(1))) < 0))
    return {"c0": float(c0), "K": K.tolist(), "Q": st.Q.tolist(), "sample": X.tolist(),
            "share_of_population_with_negative_density": negative}


def numbers(acc: list[dict], inf: list[dict], st, truth_coef: dict, sd: dict) -> dict:
    out = {"population_sd_of_density": sd,
           "fixed_points": {g: {p["point"]: p["truth"] for p in inf if p["game"] == g and p["n"] == C.SAMPLE_SIZES[0]}
                            for g in C.GAMES}}
    by = {(r["game"], r["n"], r["method"], r["budget_mult"]): r for r in acc}
    # slopes and ratios for the median over samples of the error (rrmse_median), which the figure shows, and for
    # the pooled error (rrmse); in both, best_mc is the estimator with the smallest median error
    slopes, ratios = {"rrmse": {}, "rrmse_median": {}}, {"rrmse": {}, "rrmse_median": {}}
    seconds = {}
    for g in C.GAMES:
        ns = [n for n in C.SAMPLE_SIZES if (g, n, "shape", "") in by]
        n = C.SAMPLE_SIZES[-1]
        for key in slopes:
            if len(ns) >= 2:
                slopes[key][g] = {m: float(np.polyfit(np.log(ns), np.log([by[(g, n_, m, "")][key] for n_ in ns]), 1)[0])
                                  for m in ("shape", "reference") if all((g, n_, m, "") in by for n_ in ns)}
            if (g, n, "shape", "") in by:
                shape = by[(g, n, "shape", "")][key]
                ratios[key][g] = {f"best_mc_{int(b)}n_over_shape": by[(g, n, "best_mc", float(b))][key] / shape
                                  for b in C.BUDGETS if (g, n, "best_mc", float(b)) in by}
        if (g, n, "shape", "") in by:
            seconds[g] = {m: by[k]["seconds"] for k in by if k[0] == g and k[1] == n
                          for m in [k[2] + (f"_{int(k[3])}n" if k[3] != "" else "")]}
    out["slope_of_log_rrmse_in_log_n"] = slopes["rrmse"]
    out[f"error_ratios_at_n_{C.SAMPLE_SIZES[-1]}"] = ratios["rrmse"]
    out["slope_of_log_median_rrmse_in_log_n"] = slopes["rrmse_median"]
    out[f"median_error_ratios_at_n_{C.SAMPLE_SIZES[-1]}"] = ratios["rrmse_median"]
    out[f"median_seconds_at_n_{C.SAMPLE_SIZES[-1]}"] = seconds
    # the series of the runtime panels, one value per sample size
    series = [("shape", ""), ("reference", ""), *(("fastest_mc", float(b)) for b in C.BUDGETS)]
    out["sample_sizes"] = list(C.SAMPLE_SIZES)
    out["median_seconds_by_sample_size"] = {
        g: {m + (f"_{int(b)}n" if b != "" else ""): [by[(g, n, m, b)]["seconds"] for n in C.SAMPLE_SIZES]
            for m, b in series if all((g, n, m, b) in by for n in C.SAMPLE_SIZES)} for g in C.GAMES}
    cov = {}
    for g in C.GAMES:
        rows = [p for p in inf if p["game"] == g]
        if rows:
            low = min(rows, key=lambda p: p["coverage"])
            cov[g] = {"lowest_coverage": low["coverage"], "at": [low["n"], low["point"]],
                      "bias_over_sd": {f'{p["point"]}_n{p["n"]}': p["bias"] / p["sd"] for p in rows}}
    out["inference"] = cov
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=RAW_DIR)
    ap.add_argument("--out", type=Path, default=RESULTS_DIR)
    ap.add_argument("--allow-partial", action="store_true", help="summarize an incomplete set of raw outputs")
    args = ap.parse_args()

    st = C.setting()
    truth_coef = {g: st.truth(game) for g, game in C.GAMES.items()}
    sd = {g: st.truth_sd(truth_coef[g]) for g in C.GAMES}
    inputs = Inputs()
    rows = accuracy(args.raw, st, truth_coef, sd, inputs)
    inf = inference(args.raw, st, truth_coef, inputs)
    if not rows and not inf:
        raise SystemExit(f"no raw outputs under {args.raw}; run the simulation first (make simulation). "
                         "The tables in results/simulation were left untouched.")
    mixed = inputs.mixed_cells()
    if inputs.missing or mixed:
        example = f", e.g. {inputs.missing[0]}" if inputs.missing else ""
        print(f"{len(inputs.missing)} raw outputs are missing or incomplete{example}")
        if mixed:
            print(f"the outputs of {len(mixed)} cells come from several code versions, e.g. {mixed[0]}")
        if not args.allow_partial:
            raise SystemExit("nothing written; finish the runs, or pass --allow-partial")
    pooled = pool(rows, sd)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "accuracy.csv", rows)
    write_csv(args.out / "accuracy_summary.csv", pooled)
    write_csv(args.out / "inference.csv", inf)
    with open(args.out / "illustration.json", "w") as f:
        json.dump(illustration(), f)
    with open(args.out / "numbers.json", "w") as f:
        json.dump({**numbers(pooled, inf, st, truth_coef, sd), **inputs.record()}, f, indent=1)
    print(f"accuracy: {len(rows)} rows ({len(pooled)} pooled); inference: {len(inf)} rows -> {args.out}")


if __name__ == "__main__":
    main()
