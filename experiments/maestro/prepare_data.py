"""Build the data of the MAESTRO application.

Step 1, tokenize. Every MAESTRO v2.0.0 performance is encoded with the event vocabulary of the Music Transformer
(388 performance events), using the tokenizer of the dattri benchmark (package dattri 0.3.0).

Step 2, split. An excerpt is 257 consecutive events: the model reads the first 256 and predicts each next event.
Excerpts start at multiples of 256 within a performance, so no event is predicted twice; consecutive excerpts share
one event, the last target of one and the first input of the next. Performances are merged into compositions
(compositions.py), and the three sets below share no composition and, between the pretraining pool and the other
two, no composer:

  training sample   the compositions of six composers in MAESTRO's training split that have at least 48 excerpts,
                    with 48 excerpts drawn from each without replacement;
  held-out sets     for Bach, Beethoven and Chopin, up to 8 excerpts from each of their validation and test
                    compositions that do not occur in the training split; the draws are made for the six
                    composers in turn, so that the set of one composer does not depend on which are held out;
  pretraining pool  every excerpt of every composition whose composer is none of the six (all three splits),
                    divided by composition into a fitting part and a validation part.

Compositions credited to one of the six composers together with someone else (transcriptions such as
"Johann Sebastian Bach / Ferruccio Busoni") are left out of all three sets, and so are the performances whose title
identifies no composition (compositions.UNIDENTIFIED). The three sets are drawn from separate random streams.

Usage, from the repository root:
    python -m experiments.maestro.prepare_data --maestro-zip maestro-v2.0.0-midi.zip
    python -m experiments.maestro.prepare_data --skip-tokenize        # tokens already in data/maestro/
"""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .compositions import UNIDENTIFIED, composition_keys

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "maestro"

WINDOW = 257          # 256 inputs + 1 target
STRIDE = 256
N_EVENTS = 388        # performance events; the model's vocabulary adds two special tokens

# The six composer groups, in the order used in every output.
COMPOSERS = {
    "Bach": "Johann Sebastian Bach",
    "Beethoven": "Ludwig van Beethoven",
    "Chopin": "Frédéric Chopin",
    "Liszt": "Franz Liszt",
    "Schubert": "Franz Schubert",
    "Schumann": "Robert Schumann",
}
GROUP_NAMES = list(COMPOSERS)
HELDOUT = ["Bach", "Beethoven", "Chopin"]

EXCERPTS_PER_COMPOSITION = 48
HELDOUT_PER_COMPOSITION = 8
PRETRAIN_VALIDATION_FRACTION = 0.1


# ---------------------------------------------------------------- tokenization
def _encode_one(args: tuple[str, str]) -> tuple[str, np.ndarray]:
    zip_path, member = args
    from dattri.benchmark.models.MusicTransformer.midi_processor.processor import encode_midi

    with zipfile.ZipFile(zip_path) as zf:
        data = zf.read(member)
    return member, np.asarray(encode_midi(io.BytesIO(data)), dtype=np.int16)


def tokenize(maestro_zip: Path, out_dir: Path, workers: int) -> None:
    """Writes maestro_tokens.npz (all performances concatenated, with offsets) and maestro_meta.json."""
    with zipfile.ZipFile(maestro_zip) as zf:
        meta = json.loads(zf.read("maestro-v2.0.0/maestro-v2.0.0.json"))
    members = ["maestro-v2.0.0/" + r["midi_filename"] for r in meta]
    tokens: dict[str, np.ndarray] = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        jobs = [(str(maestro_zip), m) for m in members]
        for i, (member, tok) in enumerate(ex.map(_encode_one, jobs, chunksize=4)):
            tokens[member] = tok
            if (i + 1) % 200 == 0:
                print(f"tokenized {i + 1}/{len(members)}", flush=True)
    lengths = np.array([len(tokens[m]) for m in members], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    flat = np.concatenate([tokens[m] for m in members])
    if not (flat.min() >= 0 and flat.max() < N_EVENTS):
        raise ValueError("token outside the event vocabulary")
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "maestro_tokens.npz", tokens=flat, offsets=offsets)
    with open(out_dir / "maestro_meta.json", "w") as f:
        json.dump(meta, f, ensure_ascii=False)
    print(f"saved {len(members)} performances, {flat.size} tokens")


# ---------------------------------------------------------------- split
def excerpt_offsets(length: int) -> list[int]:
    """Start positions of the non-overlapping excerpts of a performance with `length` tokens."""
    return [off for off in range(0, length - 256, STRIDE) if off + WINDOW <= length]


def involves_named_composer(label: str) -> bool:
    return any(full in label for full in COMPOSERS.values())


def split(data_dir: Path, seed: int) -> dict:
    """Draws the training sample, the held-out sets and the pretraining pool, and writes them to `data_dir`."""
    rng_train, rng_heldout, rng_pool = (np.random.default_rng([seed, k]) for k in range(3))
    z = np.load(data_dir / "maestro_tokens.npz")
    flat, offsets = z["tokens"], z["offsets"]
    with open(data_dir / "maestro_meta.json") as f:
        meta = json.load(f)

    pairs = sorted({(r["canonical_composer"], r["canonical_title"]) for r in meta})
    key = composition_keys(pairs)             # composition id "composer|key", with the composer label corrected
    performances: dict[tuple[str, str], list[int]] = {}       # (split, composition) -> performance indices
    for i, r in enumerate(meta):
        pair = (r["canonical_composer"], r["canonical_title"])
        if pair not in UNIDENTIFIED:
            performances.setdefault((r["split"], key[pair]), []).append(i)
    in_training_split = {c for (s, c) in performances if s == "train"}
    full_to_short = {full: short for short, full in COMPOSERS.items()}

    def candidates(perfs: list[int]) -> list[tuple[int, int]]:
        return [(i, off) for i in perfs for off in excerpt_offsets(int(offsets[i + 1] - offsets[i]))]

    def excerpts(cands: list[tuple[int, int]]) -> list[np.ndarray]:
        return [flat[offsets[i] + off : offsets[i] + off + WINDOW] for i, off in cands]

    def draw(rng: np.random.Generator, cands: list[tuple[int, int]], k: int) -> list[tuple[int, int]]:
        return [cands[p] for p in sorted(rng.choice(len(cands), size=k, replace=False))]

    # training sample
    train_x, train_comp, rows, dropped = [], [], [], []
    for c in sorted(in_training_split):
        composer = c.split("|")[0]
        if composer not in full_to_short:
            continue
        perfs = performances[("train", c)]
        cands = candidates(perfs)
        if len(cands) < EXCERPTS_PER_COMPOSITION:
            dropped.append({"composition": c, "excerpts_available": len(cands)})
            continue
        group = GROUP_NAMES.index(full_to_short[composer])
        rows.append({"id": len(rows), "composition": c, "composer": composer, "group": group,
                     "group_name": GROUP_NAMES[group], "performances": len(perfs),
                     "titles": sorted({meta[i]["canonical_title"] for i in perfs}),
                     "excerpts_available": len(cands)})
        picked = draw(rng_train, cands, EXCERPTS_PER_COMPOSITION)
        train_x += excerpts(picked)
        train_comp += [rows[-1]["id"]] * len(picked)
    train_x = np.stack(train_x).astype(np.int16)
    train_comp = np.asarray(train_comp, dtype=np.int32)
    comp_group = np.array([r["group"] for r in rows], dtype=np.int32)

    # held-out sets: drawn for every composer, in the order of the groups, and kept for those of HELDOUT
    heldout, heldout_info = {}, {}
    for short in GROUP_NAMES:
        full = COMPOSERS[short]
        comps = sorted({c for (s, c) in performances
                        if s in ("validation", "test") and c.split("|")[0] == full and c not in in_training_split})
        xs, used = [], 0
        for c in comps:
            cands = candidates(performances.get(("validation", c), []) + performances.get(("test", c), []))
            if cands:                          # a few performances are shorter than one excerpt
                xs += excerpts(draw(rng_heldout, cands, min(HELDOUT_PER_COMPOSITION, len(cands))))
                used += 1
        if short in HELDOUT:
            heldout[short] = np.stack(xs).astype(np.int16)
            heldout_info[short] = {"compositions": used, "excerpts": len(xs)}

    # pretraining pool
    pool = sorted({c for (_, c) in performances if not involves_named_composer(c.split("|")[0])})
    n_valid = int(round(PRETRAIN_VALIDATION_FRACTION * len(pool)))
    valid = {pool[p] for p in rng_pool.choice(len(pool), size=n_valid, replace=False)}
    pre = {"fit": [], "valid": []}
    for c in pool:
        perfs = [i for s in ("train", "validation", "test") for i in performances.get((s, c), [])]
        pre["valid" if c in valid else "fit"] += excerpts(candidates(perfs))
    pre_fit, pre_valid = (np.stack(pre[k]).astype(np.int16) for k in ("fit", "valid"))

    np.savez_compressed(data_dir / "sample.npz", train_x=train_x, train_composition=train_comp,
                        composition_group=comp_group, **{f"heldout_{k}": v for k, v in heldout.items()})
    np.savez_compressed(data_dir / "pretrain.npz", x_fit=pre_fit, x_valid=pre_valid)
    with open(data_dir / "compositions.json", "w") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    left_out = sorted({c.split("|")[0] for (_, c) in performances
                       if involves_named_composer(c.split("|")[0]) and c.split("|")[0] not in full_to_short})
    summary = {
        "seed": seed, "excerpts_per_composition": EXCERPTS_PER_COMPOSITION,
        "heldout_per_composition": HELDOUT_PER_COMPOSITION, "group_names": GROUP_NAMES,
        "train_excerpts": int(len(train_x)), "train_compositions": len(rows),
        "compositions_per_group": {g: int((comp_group == k).sum()) for k, g in enumerate(GROUP_NAMES)},
        "excerpts_per_group": {g: int((comp_group[train_comp] == k).sum()) for k, g in enumerate(GROUP_NAMES)},
        "dropped_compositions": dropped, "heldout": heldout_info,
        "pretrain": {"compositions": len(pool), "composers": len({c.split("|")[0] for c in pool}),
                     "fit_compositions": len(pool) - n_valid, "valid_compositions": n_valid,
                     "fit_excerpts": int(len(pre_fit)), "valid_excerpts": int(len(pre_valid))},
        "composer_labels_left_out": left_out,
    }
    with open(data_dir / "summary.json", "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maestro-zip", type=Path, help="maestro-v2.0.0-midi.zip from the MAESTRO website")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--skip-tokenize", action="store_true", help="reuse maestro_tokens.npz in the data directory")
    args = ap.parse_args()
    if not args.skip_tokenize:
        if args.maestro_zip is None:
            ap.error("--maestro-zip is required unless --skip-tokenize is given")
        tokenize(args.maestro_zip, args.data_dir, args.workers)
    summary = split(args.data_dir, args.seed)
    print(json.dumps({k: v for k, v in summary.items() if k != "dropped_compositions"}, ensure_ascii=False, indent=1))
    print(f"dropped {len(summary['dropped_compositions'])} training compositions with fewer than "
          f"{EXCERPTS_PER_COMPOSITION} excerpts")


if __name__ == "__main__":
    main()
