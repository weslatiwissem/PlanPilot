"""B4 - turn the generated stories into train / val / test sets, split by DOMAIN.

WHY SPLIT BY DOMAIN AND NOT RANDOMLY
    A random split puts stories from the same product in both train and test. The model then recognises the
    product's vocabulary ("invoice", "sprint", "patient") instead of the kind of work, and the test score is
    inflated. That is data leakage. Holding out WHOLE DOMAINS asks the honest question: does this work on a
    product the model has never seen? It is the same rule Agent 3 applies to boards (see board_folds() in
    agent3_risk/sprint_data.py), so both halves of the report use one standard.

WHAT IT PRODUCES
    data/processed/train.csv | val.csv | test.csv   id, area, domain, title, description, text, fold
    data/processed/splits.json                      which domains went where, the seed, the counts

    `fold` (0-4, by domain) is written so 5-fold cross-validation over domains is possible later without
    re-splitting. The fixed train/val/test split is enough for B5; the folds are there if time allows.

RUN IT
    python -m agent2_ops.data.build_dataset
    python -m agent2_ops.data.build_dataset --val-domains 4 --test-domains 4 --seed 42
    python -m agent2_ops.data.build_dataset --report          # describe the existing split, change nothing
"""
import argparse
import csv
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

DEFAULT_IN = "data/processed/stories_synthetic.csv"
DEFAULT_DIR = "data/processed"
OUT_FIELDS = ["id", "area", "domain", "title", "description", "text", "fold", "model", "label_set_id"]

# Same guards as the generator, applied again: this file is the last gate before training, and a row that
# slipped through earlier (or was edited by hand) must not reach the model.
BANNED = re.compile(r"\b(back[- ]?end|front[- ]?end|dev\s?ops|quality assurance|"
                    r"infrastructure team|qa team|backend team|frontend team)\b", re.I)
MIN_TITLE_WORDS, MAX_TITLE_WORDS, MIN_DESC_CHARS = 3, 14, 20

# Characters an LLM reaches for that tokenize differently from their plain equivalents, for no gain:
# a non-breaking hyphen in "real-time" is a different token from the ASCII one, so the model sees two
# unrelated words. Normalising removes that noise.
PUNCT = {
    "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "−": "-",
    "‘": "'", "’": "'", "‚": "'", "‛": "'",
    "“": '"', "”": '"', "„": '"',
    "…": "...", " ": " ", "​": "",
}


# --------------------------------------------------------------------------- cleaning
def clean_text(value: str) -> str:
    text = unicodedata.normalize("NFKC", str(value or ""))
    for bad, good in PUNCT.items():
        text = text.replace(bad, good)
    return " ".join(text.split())


def normalise(title: str) -> str:
    """Key for duplicate detection: lowercase, letters and digits only."""
    return re.sub(r"[^a-z0-9 ]", "", clean_text(title).lower()).strip()


def load_and_clean(path: str) -> Tuple[List[dict], Counter]:
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"{path} is empty. Generate the stories first.")
    for col in ("area", "domain", "title", "description"):
        if col not in rows[0]:
            raise SystemExit(f"{path} has no '{col}' column.")

    dropped: Counter = Counter()
    out: List[dict] = []
    for r in rows:
        title, description = clean_text(r["title"]), clean_text(r["description"])
        if not (MIN_TITLE_WORDS <= len(title.split()) <= MAX_TITLE_WORDS):
            dropped["title_length"] += 1
            continue
        if len(description) < MIN_DESC_CHARS:
            dropped["thin_description"] += 1
            continue
        if BANNED.search(f"{title} {description}"):
            dropped["banned_word"] += 1
            continue
        out.append({**r, "title": title, "description": description,
                    "text": f"{title}. {description}"})     # rebuilt AFTER cleaning, never trusted from the file
    return out, dropped


def drop_duplicates(rows: List[dict]) -> Tuple[List[dict], Counter, List[str]]:
    """Two different problems, handled differently.

    Same title inside one area      -> keep the first, drop the rest. Harmless repetition.
    Same title across TWO areas     -> drop EVERY copy. The same input with two labels is a contradiction:
                                       whichever one the model learns, the other says it is wrong.
    """
    by_key: Dict[str, List[dict]] = defaultdict(list)
    for r in rows:
        by_key[normalise(r["title"])].append(r)

    kept: List[dict] = []
    dropped: Counter = Counter()
    conflicts: List[str] = []
    for key, group in by_key.items():
        areas = {r["area"] for r in group}
        if len(areas) > 1:
            dropped["cross_area_conflict"] += len(group)
            conflicts.append(f"{group[0]['title']}  ({', '.join(sorted(areas))})")
            continue
        kept.append(group[0])
        dropped["within_area_duplicate"] += len(group) - 1
    return kept, dropped, conflicts


# --------------------------------------------------------------------------- splitting
def assign_domains(rows: List[dict], n_val: int, n_test: int, seed: int,
                   min_per_area: int, tries: int = 200) -> Tuple[Dict[str, str], int]:
    """Give every domain to exactly one split.

    A plain shuffle can hand all four test domains to the ones that happen to hold few `devops` rows,
    leaving an area almost unmeasurable. So shuffles are tried until one gives every area at least
    `min_per_area` rows in val and in test; the seed that worked is recorded in splits.json.
    """
    import random

    domains = sorted({r["domain"] for r in rows})
    if len(domains) < n_val + n_test + 1:
        raise SystemExit(f"only {len(domains)} domains: not enough for {n_val} val + {n_test} test + train")
    areas = sorted({r["area"] for r in rows})
    counts: Dict[Tuple[str, str], int] = Counter((r["domain"], r["area"]) for r in rows)

    for attempt in range(tries):
        used = seed + attempt
        shuffled = domains[:]
        random.Random(used).shuffle(shuffled)
        test, val = shuffled[:n_test], shuffled[n_test:n_test + n_val]
        ok = all(sum(counts[(d, a)] for d in group) >= min_per_area
                 for group in (test, val) for a in areas)
        if ok or attempt == tries - 1:
            mapping = {d: "train" for d in shuffled[n_test + n_val:]}
            mapping.update({d: "val" for d in val})
            mapping.update({d: "test" for d in test})
            if not ok:
                print(f"WARNING: no split in {tries} tries gave every area {min_per_area}+ rows in val and "
                      f"test. Using the last one; the thin areas are listed below.")
            return mapping, used
    raise AssertionError("unreachable")


def assign_folds(domains: List[str], n_folds: int, seed: int) -> Dict[str, int]:
    """Whole domains to folds, for optional cross-validation later."""
    import random

    shuffled = sorted(domains)
    random.Random(seed).shuffle(shuffled)
    return {d: i % n_folds for i, d in enumerate(shuffled)}


# --------------------------------------------------------------------------- checks
def check(splits: Dict[str, List[dict]]) -> None:
    """Fail loudly. A silent leak here invalidates every number produced afterwards."""
    domains = {name: {r["domain"] for r in rows} for name, rows in splits.items()}
    for a in splits:
        for b in splits:
            if a < b:
                shared = domains[a] & domains[b]
                assert not shared, f"domain in both {a} and {b}: {sorted(shared)}"
    titles = {name: {normalise(r["title"]) for r in rows} for name, rows in splits.items()}
    for a in splits:
        for b in splits:
            if a < b:
                shared = titles[a] & titles[b]
                assert not shared, f"identical title in {a} and {b}: {sorted(shared)[:3]}"


# --------------------------------------------------------------------------- output
def write_split(out_dir: str, name: str, rows: List[dict]) -> str:
    path = Path(out_dir) / f"{name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=OUT_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return str(path)


def describe(splits: Dict[str, List[dict]], areas: List[str]) -> None:
    print(f"\n{'split':<8}{'rows':>7}{'domains':>9}" + "".join(f"{a[:9]:>10}" for a in areas))
    for name in ("train", "val", "test"):
        rows = splits[name]
        c = Counter(r["area"] for r in rows)
        print(f"{name:<8}{len(rows):>7}{len({r['domain'] for r in rows}):>9}"
              + "".join(f"{c.get(a, 0):>10}" for a in areas))

    train = Counter(r["area"] for r in splits["train"])
    n, k = sum(train.values()), len(areas)
    print("\nclass weights for training (n / (k * count), balanced):")
    print("  " + "  ".join(f"{a}={n / (k * train[a]):.2f}" if train[a] else f"{a}=NA" for a in areas))
    smallest = min((len(splits[s]) for s in ("val", "test")), default=0)
    if smallest < 100:
        print(f"\n  Note: the smallest evaluation split has {smallest} rows. Report the metric with its "
              f"uncertainty\n  (a bootstrap interval over domains), not as a bare percentage.")


# --------------------------------------------------------------------------- main
def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(prog="python -m agent2_ops.data.build_dataset")
    p.add_argument("--in", dest="src", default=DEFAULT_IN)
    p.add_argument("--out-dir", default=DEFAULT_DIR)
    p.add_argument("--val-domains", type=int, default=4)
    p.add_argument("--test-domains", type=int, default=4)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-per-area", type=int, default=20,
                   help="minimum rows per area in val and in test; shuffles are retried until met")
    p.add_argument("--report", action="store_true", help="describe the existing split and stop")
    args = p.parse_args(argv)

    if args.report:
        path = Path(args.out_dir) / "splits.json"
        if not path.exists():
            raise SystemExit(f"{path} not found - build the dataset first.")
        print(json.dumps(json.loads(path.read_text(encoding="utf-8")), indent=2))
        return

    rows, dropped_clean = load_and_clean(args.src)
    rows, dropped_dup, conflicts = drop_duplicates(rows)
    areas = sorted({r["area"] for r in rows})

    print(f"{args.src}: {sum(dropped_clean.values()) + sum(dropped_dup.values()) + len(rows)} rows read, "
          f"{len(rows)} kept")
    for label, counter in (("cleaning", dropped_clean), ("duplicates", dropped_dup)):
        shown = ", ".join(f"{k} {v}" for k, v in counter.items() if v)
        print(f"  dropped in {label}: {shown or 'none'}")
    if conflicts:
        print(f"  CONFLICTS - the same story under two areas, every copy dropped ({len(conflicts)}):")
        for c in conflicts[:5]:
            print(f"    {c}")

    mapping, used_seed = assign_domains(rows, args.val_domains, args.test_domains,
                                        args.seed, args.min_per_area)
    folds = assign_folds(sorted({r["domain"] for r in rows}), args.folds, args.seed)

    splits: Dict[str, List[dict]] = {"train": [], "val": [], "test": []}
    for r in rows:
        r["fold"] = folds[r["domain"]]
        splits[mapping[r["domain"]]].append(r)

    check(splits)
    paths = {name: write_split(args.out_dir, name, rows_) for name, rows_ in splits.items()}

    meta = {
        "source": args.src,
        "label_set_id": rows[0].get("label_set_id", ""),
        "seed_requested": args.seed,
        "seed_used": used_seed,
        "split_by": "domain",
        "domains": {name: sorted({r["domain"] for r in rows_}) for name, rows_ in splits.items()},
        "counts": {name: dict(Counter(r["area"] for r in rows_)) for name, rows_ in splits.items()},
        "rows": {name: len(rows_) for name, rows_ in splits.items()},
        "folds_by_domain": folds,
        "dropped": {**dict(dropped_clean), **dict(dropped_dup)},
        "conflicts": conflicts,
    }
    meta_path = Path(args.out_dir) / "splits.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    describe(splits, areas)
    print(f"\nwritten: {', '.join(paths.values())}, {meta_path}")
    print(f"domains held out -> val: {', '.join(meta['domains']['val'])}")
    print(f"                    test: {', '.join(meta['domains']['test'])}")
    if used_seed != args.seed:
        print(f"(seed {args.seed} gave a thin split; seed {used_seed} was used - it is in splits.json)")


if __name__ == "__main__":
    main(sys.argv[1:])
