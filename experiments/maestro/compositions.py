"""Group MAESTRO performances into compositions.

MAESTRO's canonical titles are not canonical: the same composition appears under several title strings, which differ
in spelling, in the performer, in whether a single movement or the complete work is played, and in whether a
catalogue number is given. Performances of one composition are strongly dependent, so the composition is the
sampling unit of the application, and two titles of one composition must end up in the same group.

Each title is given one or more identifiers, and titles of the same composer that share an identifier are merged
(connected components). The rule is conservative: when in doubt it merges, since a group that is too large only
makes the standard errors larger.

Identifiers of every title:
  1. its catalogue number: BWV, WoO, Schubert D (opus numbers mapped to D), Mozart K/KV, Haydn Hob, Liszt S,
     Scarlatti K/L, otherwise Op (+ No); an un-numbered opus title (e.g. "Etudes Op. 10") is merged with all numbered
     items of that opus;
  2. failing that, the normalised title (lower case, letters and digits only).

Further identifiers for the six composers of the application, where titles often omit the catalogue number:
  Bach      the book and key of the Well-Tempered Clavier; the number of an English Suite, French Suite or Partita,
            and the key of a Partita;
  Chopin    the number of a Ballade, Scherzo or Sonata; the Barcarolle, the Berceuse and the Polonaise-Fantaisie,
            of which he wrote one each;
  Liszt     the number of a Transcendental Etude; the Hungarian Rhapsodies (one group); names that identify one
            work (the Dante Sonata, the first Mephisto Waltz, the Rhapsodie espagnole, the Rigoletto paraphrase,
            La Campanella, Venezia e Napoli with its Tarantella, the concert etudes, the Sonata in B minor);
  Schubert  for a sonata, its key in place of the Deutsch number (see below); the Wanderer Fantasy;
  Schumann  Kreisleriana, the Symphonic Etudes, Carnaval, the Abegg Variations, and the key of a sonata.

Errors in MAESTRO's metadata that the rule works around:
  - two performances carry the wrong composer (CORRECTED_COMPOSER);
  - the Deutsch numbers of Schubert's sonatas were incremented by mistake, so that the Sonata in B-flat major
    D. 960 also appears as D. 961, 962 and 963 and "D. 961" names sonatas in three keys. A Schubert sonata is
    therefore identified by its key; sonatas in the same key are merged.
"""

from __future__ import annotations

import re
import unicodedata

CORRECTED_COMPOSER = {
    ("Frédéric Chopin", "Preludes, Book II, L 123, VI. Général Lavine - eccentric"): "Claude Debussy",
    ("Frédéric Chopin", 'Variations and Fugue in E-flat Major, Op. 35, "Eroica"'): "Ludwig van Beethoven",
}

# Titles that no pattern below resolves: (composer, title) -> identifier of the same composition
ALIASES = {
    ("Frédéric Chopin", "Nocturne in Db"): "Op27/2",         # his only nocturne in D-flat major
    ("Robert Schumann", "Sonata F# Minor"): "Op11",           # Sonata No. 1 in F-sharp minor
}

# Schubert: opus numbers that correspond to Deutsch numbers (titles use either)
SCHUBERT_OP_TO_D = {"90": "899", "142": "935", "94": "780", "15": "760", "143": "784", "53": "850",
                    "42": "845", "78": "894", "120": "664", "164": "537", "147": "575"}

KEY_RE = re.compile(
    r"\bin\s+([A-Ga-g])(?:[\s-]*(sharp|flat|#|b(?![a-z])|is|es))?(?:[\s-]*(major|minor|moll|dur|maj\b|min\b))?", re.I)

# A name (lower case, without accents, matched as whole words) -> identifier
LISZT_NAMES = [
    ("dante", "Dante"), ("mephisto", "Mephisto"), ("espagnole|rhapsody esp|spanish rhapsody", "Espagnole"),
    ("rigoletto", "Rigoletto"), ("campanella", "S141"), ("venezia e napoli|tarantella", "VeneziaENapoli"),
    ("leggierezza|sospiro", "S144"), ("gnomenreigen", "S145/2"), ("waldesrauschen", "S145/1"),
    ("don juan", "DonJuan"), ("hungarian rhapsody", "S244"),
]
SCHUMANN_NAMES = [("kreisleriana", "Kreisleriana"), ("symphonic etudes", "SymphonicEtudes"),
                  ("carnaval", "Carnaval"), ("abegg", "Abegg")]
CHOPIN_NAMES = [("barcarolle", "Barcarolle"), ("berceuse", "Berceuse"), ("polonaise-fanta[a-z]*", "PolonaiseFantaisie")]

# Titles that identify no composition; their performances are left out of every set
UNIDENTIFIED = {("Johann Sebastian Bach", "Prelude & Fugue")}


def _norm(t: str) -> str:
    return t.replace(" ", " ").replace("’", "'")


def _plain(t: str) -> str:
    """Lower case without accents."""
    return "".join(ch for ch in unicodedata.normalize("NFKD", t) if not unicodedata.combining(ch)).lower()


def _named(names: list[tuple[str, str]], plain_title: str) -> list[str]:
    return [tag for pattern, tag in names if re.search(rf"\b(?:{pattern})\b", plain_title)]


def _key_of(t: str) -> str:
    m = KEY_RE.search(t)
    if not m:
        return ""
    note = m.group(1).upper()
    acc = (m.group(2) or "").lower()
    acc = {"sharp": "#", "#": "#", "is": "#", "flat": "b", "b": "b", "es": "b"}.get(acc, "")
    mode = (m.group(3) or "major").lower()
    mode = "minor" if mode in ("minor", "moll", "min") else "major"
    if note == "B" and "moll" in t.lower() and not acc:  # German "B-Moll" = B-flat minor
        acc = "b"
    enh = {"C#": "Db", "D#": "Eb", "F#": "Gb", "G#": "Ab", "A#": "Bb"}
    k = note + acc
    return enh.get(k, k) + mode


ITEM = r"(?:\s*/\s*(\d+)|\s*,?\s*(?:Nos?|Nr)\.?\s*(\d+))?"  # item number right after a catalogue number


def _item(m: re.Match, i: int) -> str | None:
    return m.group(i) or m.group(i + 1)


def _wtc(t: str) -> str | None:
    """Book and key of a title from the Well-Tempered Clavier, e.g. "WTCI:Dbmajor"."""
    if not re.search(r"\b(WTC|WTK|Well[- ]Tempered|Book)", t, re.I):
        return None
    bm = re.search(r"\b(?:WTC|WTK|Book)\s*(II|I|2|1)\b", t, re.I)
    book = "II" if bm and bm.group(1).upper() in ("II", "2") else "I"
    return f"WTC{book}:{_key_of(t)}"


def catalogue_key(composer: str, title: str) -> tuple[str, bool]:
    """(key, is_set_without_item): the catalogue number of a title, or its normalised title. Keys with an item
    look like "Op10/3"; an opus given without an item is a set."""
    t = _norm(title)
    c = composer
    m = re.search(r"\bBWV\.?\s*(\d+)", t, re.I)
    if m:
        return "BWV" + m.group(1), False
    if "Bach" in c and _wtc(t):
        return _wtc(t), False
    m = re.search(r"\bWoO\.?\s*(\d+)", t, re.I)
    if m:
        return "WoO" + m.group(1), False
    if "Schubert" in c:
        mo = re.search(r"\bOp(?:us)?\.?\s*(\d+)" + ITEM, t, re.I)
        md = re.search(r"\bD\.?\s*(\d{2,3})\b" + ITEM, t)
        d = md.group(1) if md else (SCHUBERT_OP_TO_D.get(mo.group(1)) if mo else None)
        if d:
            item = (_item(mo, 2) if mo else None) or (_item(md, 2) if md else None)
            if not item:
                mi = re.search(r"\bNo\.?\s*(\d+)", t)
                item = mi.group(1) if mi and d in SCHUBERT_OP_TO_D.values() else None
            return f"D{d}" + (f"/{item}" if item else ""), item is None and d in SCHUBERT_OP_TO_D.values()
    if "Mozart" in c:
        m = re.search(r"\bKV?\.?\s*(\d{2,3})", t)
        if m:
            return "K" + m.group(1), False
    if "Haydn" in c:
        m = re.search(r"\bHob\.?\s*([XVI]+)\s*[:/]?\s*(\d+)", t, re.I)
        if m:
            return f"Hob{m.group(1).upper()}:{m.group(2)}", False
    if "Liszt" in c:
        m = re.search(r"\bS\.?\s*(\d{2,3})\b" + ITEM, t)
        if m:
            item = _item(m, 2)
            return f"S{m.group(1)}" + (f"/{item}" if item else ""), item is None
    if "Scarlatti" in c:
        m = re.search(r"\b([KL])\.?\s*(\d{1,3})\b", t)
        if m:
            return m.group(1) + m.group(2), False
    m = re.search(r"\bOp(?:us)?\.?\s*(\d+)[a-z]?" + ITEM, t, re.I)
    if m:
        item = _item(m, 2)
        if item:
            return f"Op{m.group(1)}/{item}", False
        return f"Op{m.group(1)}", True
    return "T:" + re.sub(r"[^a-z0-9]", "", t.lower()), False


def identifiers(composer: str, title: str) -> tuple[list[str], bool]:
    """All identifiers of a title, the catalogue key first, and whether that key is an opus set."""
    t = _norm(title)
    p = _plain(t)
    key, is_set = catalogue_key(composer, title)
    keys = [key]
    if (composer, title) in ALIASES:
        keys.append(ALIASES[(composer, title)])
    if composer == "Johann Sebastian Bach":
        if _wtc(t):
            keys.append(_wtc(t))
        for name, tag in (("english suite", "EnglishSuite"), ("french suite", "FrenchSuite"), ("partita", "Partita")):
            if name in p:
                m = re.search(name + r"\s*(?:no\.?)?\s*(\d)\b", p)
                if m:
                    keys.append(f"{tag}{m.group(1)}")
                if name == "partita" and _key_of(t):
                    keys.append(f"Partita:{_key_of(t)}")
    elif composer == "Frédéric Chopin":
        for genre in ("ballade", "scherzo", "sonata"):
            m = re.search(rf"\b{genre}\s*(?:no\.?)?\s*(\d)\b", p)
            if m:
                keys.append(f"{genre.capitalize()}{m.group(1)}")
        keys += _named(CHOPIN_NAMES, p)
    elif composer == "Franz Liszt":
        m = re.search(r"(?:transcendental etude|etudes d'execution transcendante),?\s*no\.?\s*(\d+)", p)
        if m:
            keys.append(f"TranscendentalEtude{m.group(1)}")
        keys += _named(LISZT_NAMES, p)
        if re.search(r"\bsonata\b", p) and not re.search(r"\bdante\b", p):
            keys.append("S178")                                  # his one piano sonata
    elif composer == "Franz Schubert":
        if re.search(r"\bson(?:ata\b|\.)", p):
            keys, is_set = [f"Sonata:{_key_of(t)}"], False        # the key replaces the Deutsch number
        if re.search(r"\bwanderer\b", p):
            keys.append("Wanderer")
    elif composer == "Robert Schumann":
        keys += _named(SCHUMANN_NAMES, p)
        if re.search(r"\bsonata\b", p) and _key_of(t):
            keys.append(f"Sonata:{_key_of(t)}")
    return keys, is_set


def composition_keys(pairs: list[tuple[str, str]]) -> dict[tuple[str, str], str]:
    """Maps each (composer, title) of MAESTRO to a composition id "composer|key", where the composer is the
    corrected one and the key is the first identifier, in sorted order, of the group that the title belongs to."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        parent[find(a)] = find(b)

    first: dict[tuple[str, str], str] = {}
    sets: set[str] = set()
    for pair in pairs:
        composer = CORRECTED_COMPOSER.get(pair, pair[0])
        keys, is_set = identifiers(composer, pair[1])
        nodes = [f"{composer}|{k}" for k in keys]
        first[pair] = nodes[0]
        if is_set:
            sets.add(nodes[0])
        for node in nodes[1:]:
            union(nodes[0], node)
    for node in list(parent) + list(first.values()):
        find(node)
        composer, key = node.split("|", 1)
        if "/" in key and f"{composer}|{key.split('/')[0]}" in sets:   # the whole set contains this item
            union(node, f"{composer}|{key.split('/')[0]}")
    members: dict[str, list[str]] = {}
    for node in parent:
        members.setdefault(find(node), []).append(node)
    name = {root: min(nodes, key=_preference) for root, nodes in members.items()}
    return {pair: name[find(node)] for pair, node in first.items()}


def _preference(node: str) -> tuple[int, str]:
    """Catalogue numbers name a group before descriptive identifiers, and those before bare titles."""
    key = node.split("|", 1)[1]
    if re.match(r"(BWV|WoO|Op|D|K|L|S|Hob)[\dXVI]", key):
        return 0, node
    return (2 if key.startswith("T:") else 1), node
