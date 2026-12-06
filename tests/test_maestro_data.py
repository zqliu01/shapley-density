"""Checks of the composition grouping and of the split of MAESTRO.

The tests of the split need the prepared data (data/maestro) and are skipped when it is absent.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from experiments.maestro import prepare_data as P
from experiments.maestro.compositions import composition_keys

BACH, BEETHOVEN, CHOPIN = "Johann Sebastian Bach", "Ludwig van Beethoven", "Frédéric Chopin"
LISZT, SCHUBERT, SCHUMANN = "Franz Liszt", "Franz Schubert", "Robert Schumann"


def groups(pairs: list[tuple[str, str]]) -> list[str]:
    key = composition_keys(pairs)
    return [key[p] for p in pairs]


def test_catalogue_numbers_and_opus_sets():
    g = groups([
        (BACH, "Prelude and Fugue in D Major, WTC I, BWV 850"),
        (BACH, "Prelude and Fugue in D major, BWV 850"),
        (BACH, "Toccata in E Minor, BWV 914"),
        (CHOPIN, "Etudes Op. 10"),
        (CHOPIN, "Etude Op. 10 No. 3"),
        (CHOPIN, "Etude Op. 25 No. 3"),
        (SCHUBERT, "Impromptu Op. 142 No. 3 in B-flat Major"),
        (SCHUBERT, "Impromptu in B-flat Major, D. 935 No. 3"),
    ])
    assert g[0] == g[1] != g[2]
    assert g[3] == g[4] != g[5]                     # an opus set absorbs its numbered items
    assert g[6] == g[7]                             # Schubert: opus and Deutsch numbers agree


def test_titles_without_catalogue_numbers_join_their_composition():
    g = groups([
        (BACH, "Prelude and Fugue in C-sharp Major, WTC I"),
        (BACH, "Prelude and Fugue in C-Sharp Major, WTC I, BWV 848"),
        (BACH, "Prelude and Fugue in B-Moll, No. 22 WTKII"),
        (BACH, "Prelude and Fugue in B-flat Minor, WTC II"),
        (BACH, "Partita No. 2 in C Minor, I. Sinfonia"),
        (BACH, "Partita in C Minor, BWV 826"),
        (BACH, "Prelude from the English Suite No. 6"),
        (BACH, "Prelude from English Suite No. 6 in D Minor, BWV 811"),
    ])
    assert g[0] == g[1] and g[2] == g[3] and g[4] == g[5] and g[6] == g[7]
    assert len(set(g)) == 4
    g = groups([
        (CHOPIN, "Ballade No. 2 in F Major"),
        (CHOPIN, "Ballade No. 2 in F Major, Op. 38"),
        (CHOPIN, "Barcarolle in F#"),
        (CHOPIN, "Barcarolle, Op. 60"),
        (CHOPIN, "Sonata No. 3"),
        (CHOPIN, "Sonata 3 Op. 58"),
        (CHOPIN, "Nocturne in Db"),
        (CHOPIN, "Nocturne Op. 27 No. 2 in D-flat Major"),
        (CHOPIN, "Etude Op. 10 No. 1"),
        (CHOPIN, "Etude Op. 25 No. 1"),
    ])
    assert g[0] == g[1] and g[2] == g[3] and g[4] == g[5] and g[6] == g[7]
    assert g[8] != g[9]                             # the number of an opus item is not the number of the piece
    assert len(set(g)) == 6
    g = groups([
        (LISZT, "Dante Sonata"),
        (LISZT, "Après une lecture de Dante: Fantasia quasi Sonata, S.161, No. 7"),
        (LISZT, "Études d'exécution transcendante, No. 4, \"Mazeppa\" S.139/4"),
        (LISZT, "Transcendental Etude No. 4 \"Mazeppa\""),
        (LISZT, "Sonata in B Min."),
        (LISZT, "Sonata in B Minor, S. 178"),
        (LISZT, "Spanish Rhapsody"),
        (LISZT, "Rhapsodie Espagnole, S. 254"),
        (LISZT, "Tarantelle di Bravura, S. 386"),
        (LISZT, "Tarantella"),
        (LISZT, "Venezia e Napoli, S. 162"),
    ])
    assert g[0] == g[1] and g[2] == g[3] and g[4] == g[5] and g[6] == g[7] and g[9] == g[10]
    assert len(set(g)) == 6                         # "transcendante" is not Dante; Tarantelle is not the Tarantella
    g = groups([
        (SCHUMANN, "Kreisleriana"),
        (SCHUMANN, "Kreisleriana, Op. 16"),
        (SCHUMANN, "Sonata F# Minor"),
        (SCHUMANN, "Sonata No. 1 in F-sharp Minor, Op. 11"),
        (SCHUMANN, "Sonata No. 2 in G Minor, Op. 22"),
    ])
    assert g[0] == g[1] and g[2] == g[3] != g[4]


def test_schubert_sonatas_are_identified_by_key():
    g = groups([
        (SCHUBERT, "Sonata in B-flat Major, D. 960"),
        (SCHUBERT, "Son. in Bb D.961"),
        (SCHUBERT, "Sonata in A D961"),
        (SCHUBERT, "Sonata in A Major, D. 959 (Complete)"),
        (SCHUBERT, "Sonata in C  Minor, D. 961"),
        (SCHUBERT, "Sonata in C Minor, D. 958"),
        (SCHUBERT, "Sonata in A Min."),
        (SCHUBERT, "Sonata in A Minor, D. 845"),
    ])
    assert g[0] == g[1] and g[2] == g[3] and g[4] == g[5] and g[6] == g[7]
    assert len(set(g)) == 4


def test_wrong_composer_labels_are_corrected():
    g = groups([
        (CHOPIN, "Preludes, Book II, L 123, VI. Général Lavine - eccentric"),
        (CHOPIN, 'Variations and Fugue in E-flat Major, Op. 35, "Eroica"'),
        (BEETHOVEN, "Eroica Variations, Op. 35"),
        (CHOPIN, "Sonata No. 2 in B-flat Minor, Op. 35"),
    ])
    assert g[0].startswith("Claude Debussy|")
    assert g[1] == g[2] and g[1].startswith(BEETHOVEN + "|")
    assert g[3].startswith(CHOPIN + "|") and g[3] != g[1]


def test_excerpts_do_not_overlap_beyond_the_shared_boundary_token():
    offsets = P.excerpt_offsets(1000)
    assert offsets == [0, 256, 512]
    assert all(off + P.WINDOW <= 1000 for off in offsets)
    assert P.excerpt_offsets(256) == [] and P.excerpt_offsets(257) == [0]


def test_joint_composer_labels_are_recognised():
    assert P.involves_named_composer("Johann Sebastian Bach / Ferruccio Busoni")
    assert P.involves_named_composer("Franz Liszt")
    assert not P.involves_named_composer("Johannes Brahms")


@pytest.fixture(scope="module")
def data():
    if not (P.DATA_DIR / "sample.npz").exists():
        pytest.skip("data/maestro has not been prepared")
    with open(P.DATA_DIR / "summary.json") as f:
        summary = json.load(f)
    with open(P.DATA_DIR / "compositions.json") as f:
        compositions = json.load(f)
    return np.load(P.DATA_DIR / "sample.npz"), np.load(P.DATA_DIR / "pretrain.npz"), summary, compositions


def test_training_sample_is_balanced_over_compositions(data):
    sample, _, summary, compositions = data
    per_composition = np.bincount(sample["train_composition"])
    assert (per_composition == P.EXCERPTS_PER_COMPOSITION).all()
    assert len(per_composition) == len(compositions) == summary["train_compositions"]
    assert {c["composer"] for c in compositions} == set(P.COMPOSERS.values())
    assert len({c["composition"] for c in compositions}) == len(compositions)
    assert [c["group"] for c in compositions] == sample["composition_group"].tolist()


def test_the_three_sets_share_no_excerpt(data):
    sample, pretrain, _, _ = data

    def keys(a: np.ndarray) -> set[bytes]:
        return {row.tobytes() for row in a}

    train = keys(sample["train_x"])
    heldout = set().union(*[keys(sample[f"heldout_{c}"]) for c in P.HELDOUT])
    pool = keys(pretrain["x_fit"]) | keys(pretrain["x_valid"])
    assert not (train & heldout) and not (train & pool) and not (heldout & pool)
    assert not (keys(pretrain["x_fit"]) & keys(pretrain["x_valid"]))


def test_heldout_sets_do_not_depend_on_which_composers_are_held_out(data, tmp_path, monkeypatch):
    """The held-out draws are made for the six composers in turn, so holding out all of them leaves the sets of
    the composers that are held out now unchanged."""
    if not (P.DATA_DIR / "maestro_tokens.npz").exists():
        pytest.skip("the tokens are not in data/maestro")
    sample, _, summary, _ = data
    kept = list(P.HELDOUT)
    for name in ("maestro_tokens.npz", "maestro_meta.json"):
        (tmp_path / name).symlink_to(P.DATA_DIR / name)
    monkeypatch.setattr(P, "HELDOUT", list(P.GROUP_NAMES))
    P.split(tmp_path, summary["seed"])
    all_six = np.load(tmp_path / "sample.npz")
    assert {f"heldout_{c}" for c in P.GROUP_NAMES} <= set(all_six.files)
    for c in kept:
        assert np.array_equal(all_six[f"heldout_{c}"], sample[f"heldout_{c}"])
