"""Composer-group values with standard errors, from the Algorithm 2 runs.

Inputs: the base run and, for each of the six groups, the two runs in which the weights of that group are scaled by
1 + eps and 1 - eps (results/maestro/runs), and the sample (data/maestro). The runs must have been computed from
that sample and with one pretrained body, which the fingerprints that they record show (`check_inputs`).

Quantities, for a group S of training excerpts and each held-out set:
  group value      Phi(S) = n^{-1} sum_{j in S} phi(z_j);
  relative value   r(S) = Phi(S) / {P_n(S) Phi(Z)}, the value per excerpt of S relative to an average training
                   excerpt, where Phi(Z), the sum of the six group values, is SHAPE's estimate of the total value;
  influence        psi_S(z_j) = 1_S(z_j) phi(z_j) + d/d eps phi^(eps)(z_j), centred, where phi^(eps) is SHAPE when
                   the weights of S are scaled by 1 + eps and the derivative is the central difference of the two
                   reweighted runs. The influence function of r(S) follows by the delta method and includes the
                   uncertainty of P_n(S) and of Phi(Z), whose influence function is the sum over the six groups.

Excerpts of one composition are dependent, so every standard error is clustered by composition: the estimated
influence functions are averaged within compositions and their variance is taken across compositions.

The influence function of a group value and the standard errors come from the package (`group_influence` and
`standard_error` of shapley_density); the delta method for the relative values is written out here.

The intervals are 95% Wald intervals, one cell at a time, and the p-values are two-sided normal p-values of single
tests against a relative value of one. Neither is adjusted for the number of cells or of held-out sets.

Outputs in results/maestro: relative_values.csv, own_composer.csv, similarity.csv, event_frequencies.csv,
numbers.json.

Usage, from the repository root:
    python -m experiments.maestro.analyze
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np
from scipy.stats import spearmanr
from shapley_density import group_influence, standard_error

from .common import DATA_DIR, ROOT, density_fingerprint, sample_fingerprint
from .prepare_data import N_EVENTS

RESULTS_DIR = ROOT / "results" / "maestro"
LEVEL = 0.95


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def check_inputs(results: Path, data_dir: Path) -> None:
    """Stops unless the flow settings and every run in `results` record the sample in `data_dir` and the same
    pretrained body, every run has the horizon and the number of steps of the flow settings (twice the steps for
    the half-step check), and the density array of every run is the one that its record describes."""
    sample, flow = sample_fingerprint(data_dir), None
    for path in [results / "flow.json", *sorted((results / "runs").glob("*.json"))]:
        with open(path) as f:
            record = json.load(f)
        if not {"sample", "body"} <= record.keys() or (path.name != "flow.json" and "density" not in record):
            problem = "does not record the fingerprints of its sample, its pretrained body and its density array"
        elif record["sample"] != sample:
            problem = f"was computed from another sample than the one in {data_dir}"
        elif flow is None:
            flow = record
            continue
        elif record["body"] != flow["body"]:
            problem = "was computed with another pretrained body than flow.json"
        elif (record["T"], record["N"]) != (flow["T"], (2 if path.stem == "halfstep" else 1) * flow["N"]):
            problem = "does not have the horizon and the number of steps of flow.json"
        elif record["density"] != density_fingerprint(np.load(path.with_suffix(".phi.npy"))):
            problem = f"does not describe the density array in {path.with_suffix('.phi.npy').name}"
        else:
            continue
        raise SystemExit(f"{path} {problem}. Make the flow settings and the runs again (make maestro-flow, then "
                         "make maestro-runs FORCE=1), or prepare the data of these results again (make "
                         "maestro-data). The tables in results/maestro were left untouched.")


def load_run(runs: Path, name: str) -> tuple[dict, np.ndarray]:
    with open(runs / f"{name}.json") as f:
        meta = json.load(f)
    return meta, np.load(runs / f"{name}.phi.npy").astype(np.float64)


# ---------------------------------------------------------------- musical similarity, computed without SHAPE
def event_frequencies(excerpts: np.ndarray) -> np.ndarray:
    """Counts of the 388 performance events over a set of excerpts."""
    tokens = excerpts[excerpts < N_EVENTS]
    return np.bincount(tokens, minlength=N_EVENTS)


def jensen_shannon(counts_p: np.ndarray, counts_q: np.ndarray) -> float:
    """Jensen-Shannon divergence (natural logarithm) between two frequency vectors, with 1/2 added to each count."""
    p = (counts_p + 0.5) / (counts_p + 0.5).sum()
    q = (counts_q + 0.5) / (counts_q + 0.5).sum()
    m = (p + q) / 2
    return float(0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--results", type=Path, default=RESULTS_DIR)
    args = ap.parse_args()
    runs = args.results / "runs"
    if not (args.data_dir / "sample.npz").exists():
        raise SystemExit(f"no prepared data under {args.data_dir}; run `make maestro-data` first. "
                         "The tables in results/maestro were left untouched.")

    check_inputs(args.results, args.data_dir)

    z = np.load(args.data_dir / "sample.npz")
    comp_of, group_of_comp = z["train_composition"], z["composition_group"]     # excerpt -> composition -> group
    with open(args.data_dir / "summary.json") as f:
        summary = json.load(f)
    names = summary["group_names"]
    n, N, G = len(comp_of), len(group_of_comp), len(names)
    per_comp = np.bincount(comp_of, minlength=N)

    base, phi = load_run(runs, "base")
    evals = base["evaluations"]                                                 # held-out composers
    U = len(evals)
    mem = np.stack([group_of_comp[comp_of] == g for g in range(G)], 1).astype(float)   # (n, G)
    gain = np.array([base["gain"][u] for u in evals])

    def se_clustered(x: np.ndarray) -> np.ndarray:
        return standard_error(x, clusters=comp_of)

    V = mem.T @ phi / n                                                         # (G, U) group values
    total = V.sum(0)
    psi = np.zeros((n, G, U))
    quotient = np.zeros((G, U))                                                 # derivative of G by retraining
    for g in range(G):
        (mp, fp), (mm, fm) = load_run(runs, f"g{g}_plus"), load_run(runs, f"g{g}_minus")
        eps = mp["eps"]
        if not (mp["reweight_group"] == mm["reweight_group"] == g and abs(mm["eps"] + eps) < 1e-12):
            raise ValueError(f"runs g{g}_plus and g{g}_minus do not match group {g}")
        if not all((r["T"], r["N"], r["evaluations"]) == (base["T"], base["N"], evals) for r in (mp, mm)):
            raise ValueError(f"runs g{g}_plus and g{g}_minus do not share T, N and the held-out sets with the base run")
        psi[:, g] = group_influence((fp - fm) / (2 * eps), phi, mem[:, g])
        quotient[g] = [(mp["G"][u] - mm["G"][u]) / (2 * eps) for u in evals]
    psi_total = psi.sum(1)

    def relative(gs: list[int]) -> tuple[np.ndarray, np.ndarray]:
        """Relative value of the union of the groups gs, and its influence function (n, U)."""
        mu = mem[:, gs].sum(1, keepdims=True)
        p = float(mu.mean())
        rate = V[gs].sum(0) / p
        psi_rate = (psi[:, gs].sum(1) - rate * (mu - p)) / p
        r = rate / total
        return r, psi_rate / total - r * psi_total / total

    rel = [relative([g]) for g in range(G)]
    R = np.stack([r for r, _ in rel])                                           # (G, U)
    PSI_R = np.stack([p for _, p in rel], 1)                                    # (n, G, U)
    SE_R, SE_V = se_clustered(PSI_R), se_clustered(psi)

    normal = NormalDist()
    z_level = normal.inv_cdf(0.5 + LEVEL / 2)

    def p_value(z_stat: float) -> float:
        """Two-sided normal p-value, from the complementary error function so that a small one is not lost."""
        return math.erfc(abs(float(z_stat)) / math.sqrt(2))

    excerpts = mem.sum(0).astype(int)
    compositions = np.bincount(group_of_comp, minlength=G)

    rows = []
    for j, u in enumerate(evals):
        for g in range(G):
            rows.append({"heldout": u, "group": names[g], "own_composer": int(names[g] == u),
                         "excerpts": int(excerpts[g]), "compositions": int(compositions[g]),
                         "group_value": V[g, j], "se_group_value": SE_V[g, j],
                         "relative_value": R[g, j], "se": SE_R[g, j],
                         "ci_low": R[g, j] - z_level * SE_R[g, j], "ci_high": R[g, j] + z_level * SE_R[g, j],
                         "z_against_one": (R[g, j] - 1) / SE_R[g, j],
                         "p_against_one": p_value((R[g, j] - 1) / SE_R[g, j])})
    write_csv(args.results / "relative_values.csv", rows)

    own = []
    for j, u in enumerate(evals):
        g = names.index(u)
        r_rest, psi_rest = relative([k for k in range(G) if k != g])
        diff = R[g, j] - r_rest[j]
        se_diff = float(se_clustered(PSI_R[:, g, j] - psi_rest[:, j]))
        z_one = (R[g, j] - 1) / SE_R[g, j]
        own.append({"heldout": u, "relative_value": R[g, j], "se": SE_R[g, j],
                    "ci_low": R[g, j] - z_level * SE_R[g, j], "ci_high": R[g, j] + z_level * SE_R[g, j],
                    "z_against_one": z_one, "p_against_one": p_value(z_one),
                    "relative_value_of_the_rest": r_rest[j], "difference": diff, "se_difference": se_diff,
                    "z_difference": diff / se_diff, "p_difference": p_value(diff / se_diff)})
    write_csv(args.results / "own_composer.csv", own)

    # similarity of each group to each held-out set, from event frequencies alone
    counts = {f"group_{names[g]}": event_frequencies(z["train_x"][group_of_comp[comp_of] == g]) for g in range(G)}
    counts.update({f"heldout_{u}": event_frequencies(z[f"heldout_{u}"]) for u in evals})
    write_csv(args.results / "event_frequencies.csv",
              [{"set": k, **{f"event_{i}": int(c) for i, c in enumerate(v)}} for k, v in counts.items()])
    div = np.array([[jensen_shannon(counts[f"group_{names[g]}"], counts[f"heldout_{u}"]) for u in evals]
                    for g in range(G)])
    rho = [float(spearmanr(-div[:, j], R[:, j]).statistic) for j in range(U)]
    sim = [{"group": names[g], **{f"jsd_{u}": div[g, j] for j, u in enumerate(evals)}} for g in range(G)]
    sim.append({"group": "spearman_with_relative_value", **{f"jsd_{u}": rho[j] for j, u in enumerate(evals)}})
    write_csv(args.results / "similarity.csv", sim)

    with open(args.results / "flow.json") as f:
        flow = json.load(f)
    design_effect = (SE_R / standard_error(PSI_R)) ** 2

    # discretization check: the base run repeated with half the step size, if it has been made
    half_step = None
    if (runs / "halfstep.json").exists():
        half, phi_half = load_run(runs, "halfstep")
        if (half["T"], half["N"], half["evaluations"]) != (base["T"], 2 * base["N"], evals):
            raise ValueError("the half-step run does not have the horizon and twice the steps of the base run")
        V_half = mem.T @ phi_half / n
        R_half = V_half / mem.mean(0)[:, None] / V_half.sum(0)
        gain_half = np.array([half["gain"][u] for u in evals])
        half_step = {"N": half["N"],
                     "largest_change_of_a_relative_value_in_standard_errors": float(np.max(np.abs(R_half - R) / SE_R)),
                     "largest_change_of_a_relative_value": float(np.max(np.abs(R_half - R))),
                     "total_value_over_gain": dict(zip(evals, (V_half.sum(0) / gain_half).tolist()))}
    numbers = {
        "excerpts": n, "compositions": N, "excerpts_per_composition": int(per_comp[0]), "groups": names,
        "excerpts_per_group": excerpts.tolist(), "compositions_per_group": compositions.tolist(),
        "heldout": summary["heldout"], "pretrain": summary["pretrain"],
        "T": base["T"], "N": base["N"], "h": base["h"], "curvature_bound": flow["curvature_bound"],
        "utility_at_start": base["E0"], "utility_at_T": base["EN"], "gain": dict(zip(evals, gain.tolist())),
        "total_value": dict(zip(evals, total.tolist())),
        "total_value_over_gain": dict(zip(evals, (total / gain).tolist())),
        "confidence_level": LEVEL, "critical_value": z_level,
        "cells_with_interval_excluding_one": int(np.sum(np.abs(R - 1) > z_level * SE_R)), "cells": G * U,
        "relative_value": {u: dict(zip(names, R[:, j].tolist())) for j, u in enumerate(evals)},
        "se_relative_value": {u: dict(zip(names, SE_R[:, j].tolist())) for j, u in enumerate(evals)},
        "own_composer": {o["heldout"]: {k: v for k, v in o.items() if k != "heldout"} for o in own},
        "spearman_similarity_vs_relative_value": dict(zip(evals, rho)),
        "checks": {
            "largest_relative_gap_between_group_values_and_difference_quotients":
                float(np.max(np.abs(V - quotient) / np.abs(quotient))),
            "design_effect_of_relative_values": {"min": float(design_effect.min()),
                                                 "median": float(np.median(design_effect)),
                                                 "max": float(design_effect.max())},
            "half_step": half_step,
        },
        "seconds_per_run": {"base": base["seconds"]},
    }
    with open(args.results / "numbers.json", "w") as f:
        json.dump(numbers, f, indent=1)

    np.set_printoptions(precision=3, suppress=True)
    print(f"{n} excerpts from {N} compositions; total value / gain: {np.round(total / gain, 4)}")
    print(f"{LEVEL:.0%} intervals, one cell at a time (critical value {z_level:.3f}); "
          f"{numbers['cells_with_interval_excluding_one']} of {G * U} exclude one")
    for g in range(G):
        print(f"  {names[g]:<10}" + "  ".join(f"{R[g, j]:.3f} ({SE_R[g, j]:.3f})" for j in range(U)))
    for o in own:
        print(f"  held-out {o['heldout']:<10} own {o['relative_value']:.3f} [{o['ci_low']:.3f}, {o['ci_high']:.3f}], "
              f"z against one {o['z_against_one']:+.2f} (p = {o['p_against_one']:.2g}); "
              f"own minus rest {o['difference']:+.3f}, z {o['z_difference']:+.2f}")
    print("Spearman correlation of similarity with relative value:", np.round(rho, 2))
    print("end-to-end check:", numbers["checks"])


if __name__ == "__main__":
    main()
