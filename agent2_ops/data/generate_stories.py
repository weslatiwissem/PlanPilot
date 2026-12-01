"""B2 (Option A) - generate the training stories for M4, one (area, domain) pair at a time.

WHY GENERATED AND NOT COLLECTED
    The first attempt labelled real issues from data/raw/storypoints. A 20-row check killed it: that corpus
    is IDEs, build tools, C++ infrastructure and scientific software ("Invalid usage of ATOMIC_FLAG_INIT"),
    while PlanPilot's live input is LLM-written user stories ("Users can reset their password by email").
    Training on the first to serve the second is a domain mismatch.
    PlanPilot's input IS LLM-written user stories - Agent 1 writes them - so generating the training data
    matches the production distribution instead of approximating it. The proposal already allows synthetic
    data kept in its own version.
    The real corpus is not wasted: label_stories.py still labels it, as a second OUT-OF-DOMAIN test set.

WHAT IT PRODUCES
    data/processed/stories_synthetic.csv - one row per story:
        id, area, domain, title, description, text, model, label_set_id, source, generated_at

HOW THE PROMPT IS BUILT
    Entirely from agent2_ops/data/areas.yaml: the global `generation` block (style, anti-leakage, variety),
    the `domains` list, and each area's own `generation` block. Change the YAML, change the data - no code
    edit - and every row records the `label_set_id` that produced it.

TEMPERATURE
    0.9, not 0. Labelling wants the same answer every time; generation wants variety. A low temperature here
    produces 500 rephrasings of the same ten stories.

RUN IT
    pip install groq
    # .env:  GROQ_API_KEY=gsk_...
    python -m agent2_ops.data.generate_stories --dry-run              # print one prompt, call nothing
    python -m agent2_ops.data.generate_stories --per-area 40          # the pilot: ~12 calls
    python -m agent2_ops.data.generate_stories --per-area 250         # the real run, resumes where it left
    python -m agent2_ops.data.generate_stories --report               # stats on what already exists

SAFE TO INTERRUPT
    Each (area, domain) pair is appended as soon as it returns, and pairs already at target are skipped on
    the next run. Ctrl-C costs you at most the pair in flight.
"""
import argparse
import csv
import hashlib
import json
import os
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import yaml

AREAS_FILE = Path(__file__).with_name("areas.yaml")
DEFAULT_OUT = "data/processed/stories_synthetic.csv"
DEFAULT_MODEL = "openai/gpt-oss-20b"

PER_CALL = 12            # stories per request
TEMPERATURE = 0.9        # variety, not reproducibility - see the module docstring
MAX_RETRIES = 5
FIELDS = ["id", "area", "domain", "title", "description", "text",
          "model", "label_set_id", "source", "generated_at"]

SYSTEM = ("You write sprint backlog items for software teams. You produce varied, concrete, realistic work "
          "items and never repeat yourself. You follow formatting rules exactly.")


# --------------------------------------------------------------------------- areas.yaml
def load_areas(path: Path = AREAS_FILE) -> dict:
    with open(path, encoding="utf-8") as f:
        spec = yaml.safe_load(f)
    for key in ("areas", "generation", "domains", "label_set_id"):
        if key not in spec:
            raise ValueError(f"{path.name} is missing '{key}' (is it version 2?)")
    for name, area in spec["areas"].items():
        if "generation" not in area:
            raise ValueError(f"{path.name}: area '{name}' has no 'generation' block (is it version 2?)")
    return spec


# --------------------------------------------------------------------------- the prompt
def build_prompt(spec: dict, area_name: str, domain: str, n: int, avoid: List[str]) -> str:
    g, area = spec["generation"], spec["areas"][area_name]
    ag = area["generation"]
    out = [f"Write {n} DIFFERENT work items for this product: {domain}.", ""]
    out += ["THE KIND OF WORK", ag["focus"].strip(), "",
            "Each item must be one of these:"]
    out += [f"- {s}" for s in ag["story_shapes"]]
    out += ["", f"Do NOT write about: {ag['avoid']}.", "", "HOW TO WRITE THEM"]
    out += [f"- {r}" for r in g["style"]]
    out += ["", "RULES YOU MUST NOT BREAK"]
    out += [f"- {r}" for r in g["anti_leakage"]]
    out += [f"- {r}" for r in g["variety"]]
    if avoid:
        out += ["", "Already written for this product - write about something else entirely:"]
        out += [f"- {t}" for t in avoid[:25]]
    out += ["", f"Return exactly {n} items."]
    return "\n".join(out)


def response_schema(n: int) -> dict:
    return {
        "name": "work_items",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "title": {"type": "string"},
                            "description": {"type": "string"},
                        },
                        "required": ["title", "description"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["items"],
            "additionalProperties": False,
        },
    }


# --------------------------------------------------------------------------- validation
# Words that would hand the classifier a free answer. A story containing one is dropped:
# the model must learn from the WORK, not from a category word someone left in.
BANNED = re.compile(r"\b(back[- ]?end|front[- ]?end|dev\s?ops|quality assurance|"
                    r"infrastructure team|qa team|backend team|frontend team)\b", re.I)
MIN_TITLE_WORDS = 3
MAX_TITLE_WORDS = 14
MIN_DESC_CHARS = 20


def normalise(title: str) -> str:
    """For duplicate detection: lowercase, letters and digits only."""
    return re.sub(r"[^a-z0-9 ]", "", title.lower()).strip()


def story_id(area: str, title: str) -> str:
    return hashlib.sha1(f"{area}|{normalise(title)}".encode("utf-8")).hexdigest()[:16]


def clean(value: str, limit: int = 400) -> str:
    return " ".join(str(value or "").split())[:limit]


def validate(items: List[dict], area: str, domain: str, seen: set) -> Tuple[List[dict], Dict[str, int]]:
    """Keep the usable stories. Every rejection is counted, never silently repaired."""
    kept: List[dict] = []
    rejected = {"duplicate": 0, "banned_word": 0, "title_length": 0, "thin_description": 0}
    for item in items:
        title, description = clean(item.get("title", ""), 120), clean(item.get("description", ""))
        words = len(title.split())
        if not (MIN_TITLE_WORDS <= words <= MAX_TITLE_WORDS):
            rejected["title_length"] += 1
            continue
        if len(description) < MIN_DESC_CHARS:
            rejected["thin_description"] += 1
            continue
        if BANNED.search(f"{title} {description}"):
            rejected["banned_word"] += 1
            continue
        key = normalise(title)
        if not key or key in seen:
            rejected["duplicate"] += 1
            continue
        seen.add(key)
        kept.append({"id": story_id(area, title), "area": area, "domain": domain,
                     "title": title, "description": description,
                     "text": clean(f"{title}. {description}", 600)})
    return kept, rejected


# --------------------------------------------------------------------------- file io
def read_existing(out_path: str) -> Tuple[set, Dict[Tuple[str, str], int], Dict[str, List[str]]]:
    """(normalised titles, rows per (area, domain), recent titles per area) from what is already written."""
    seen: set = set()
    counts: Dict[Tuple[str, str], int] = {}
    titles: Dict[str, List[str]] = {}
    p = Path(out_path)
    if not p.exists():
        return seen, counts, titles
    with open(p, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            seen.add(normalise(row.get("title", "")))
            key = (row.get("area", ""), row.get("domain", ""))
            counts[key] = counts.get(key, 0) + 1
            titles.setdefault(row.get("area", ""), []).append(row.get("title", ""))
    return seen, counts, titles


def append_rows(out_path: str, rows: List[dict]) -> None:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    new_file = not p.exists()
    with open(p, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        writer.writerows(rows)


# --------------------------------------------------------------------------- the model call
def groq_caller(model: str) -> Callable[[str, dict], str]:
    try:
        from groq import Groq
    except ImportError:
        raise SystemExit("The groq package is not installed.  pip install groq  "
                         "(and add it to requirements.txt)")
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise SystemExit("GROQ_API_KEY is not set. Put it in .env (see .env.example).")
    client = Groq(api_key=key)

    def call(prompt: str, schema: dict) -> str:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
            response_format={"type": "json_schema", "json_schema": schema},
            temperature=TEMPERATURE,
        )
        return resp.choices[0].message.content

    return call


def parse(raw: str) -> List[dict]:
    try:
        data = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return []
    items = data.get("items", [])
    return items if isinstance(items, list) else []


# --------------------------------------------------------------------------- the run
def plan_pairs(spec: dict, per_area: int, counts: Dict[Tuple[str, str], int],
               per_call: int) -> List[Tuple[str, str, int]]:
    """(area, domain, how many to ask for) - what is still missing, as FULL-SIZE calls.

    Calls are filled to `per_call` and handed to the domains that currently have the fewest rows, cycling
    through the list. Spreading a small target thinly over all 20 domains would mean many 2-story calls:
    the same number of stories for several times the requests, which matters on a free tier.
    """
    domains = spec["domains"]
    todo: List[Tuple[str, str, int]] = []
    for area in spec["areas"]:
        remaining = per_area - sum(n for (a, _), n in counts.items() if a == area)
        if remaining <= 0:
            continue
        # least-used domains first, ties broken by the order in the YAML (so a re-run is deterministic)
        order = sorted(domains, key=lambda d: (counts.get((area, d), 0), domains.index(d)))
        i = 0
        while remaining > 0:
            n = min(per_call, remaining)
            todo.append((area, order[i % len(order)], n))
            remaining -= n
            i += 1
    return todo


def generate(spec: dict, pairs: List[Tuple[str, str, int]], call: Callable[[str, dict], str],
             model: str, out_path: str, seen: set, titles: Dict[str, List[str]],
             sleep: float = 0.0) -> Dict[str, int]:
    stamp = {"model": model, "label_set_id": spec["label_set_id"], "source": "synthetic"}
    totals = {"kept": 0, "duplicate": 0, "banned_word": 0, "title_length": 0,
              "thin_description": 0, "failed_calls": 0}

    for i, (area, domain, n) in enumerate(pairs, 1):
        # show the model what it already wrote for this area, so it goes somewhere else
        recent = titles.get(area, [])[-25:]
        prompt = build_prompt(spec, area, domain, n, recent)
        raw, error = None, None
        for attempt in range(MAX_RETRIES):
            try:
                raw = call(prompt, response_schema(n))
                break
            except Exception as e:                        # rate limit, timeout, 5xx
                error = e
                wait = min(60.0, 3 * (2 ** attempt)) + random.uniform(0, 1.5)
                print(f"  {area}/{domain[:28]}: {type(e).__name__}, retry in {wait:.0f}s", flush=True)
                time.sleep(wait)
        if raw is None:
            totals["failed_calls"] += 1
            print(f"  {area}/{domain[:28]}: GAVE UP ({error}). Re-run to retry.", flush=True)
            continue

        kept, rejected = validate(parse(raw), area, domain, seen)
        now = datetime.now(timezone.utc).isoformat()
        append_rows(out_path, [{**r, **stamp, "generated_at": now} for r in kept])
        titles.setdefault(area, []).extend(r["title"] for r in kept)
        totals["kept"] += len(kept)
        for k, v in rejected.items():
            totals[k] += v
        dropped = sum(rejected.values())
        note = f"  (dropped {dropped}: " + ", ".join(f"{k} {v}" for k, v in rejected.items() if v) + ")" if dropped else ""
        print(f"[{i}/{len(pairs)}] {area:<9} {domain[:34]:<35} +{len(kept)}{note}", flush=True)
        if sleep:
            time.sleep(sleep)
    return totals


# --------------------------------------------------------------------------- reporting
def report(out_path: str, spec: dict) -> dict:
    p = Path(out_path)
    if not p.exists():
        print(f"nothing generated yet ({out_path})")
        return {}
    with open(p, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        print("the file is empty")
        return {}

    areas = list(spec["areas"])
    per_area: Dict[str, List[dict]] = {}
    for r in rows:
        per_area.setdefault(r["area"], []).append(r)
    total = len(rows)

    print(f"\n{total} generated stories over {len({r['domain'] for r in rows})} domains\n")
    print(f"{'area':<12}{'rows':>8}{'share':>9}{'domains':>9}{'avg title':>11}{'avg desc':>10}")
    for a in areas:
        rs = per_area.get(a, [])
        if not rs:
            print(f"{a:<12}{0:>8}{0:>8.1%}{0:>9}{'-':>11}{'-':>10}")
            continue
        tw = sum(len(r["title"].split()) for r in rs) / len(rs)
        dc = sum(len(r["description"]) for r in rs) / len(rs)
        print(f"{a:<12}{len(rs):>8}{len(rs) / total:>8.1%}"
              f"{len({r['domain'] for r in rs}):>9}{tw:>11.1f}{dc:>10.0f}")

    uniq = len({normalise(r["title"]) for r in rows})
    dup_share = 1 - uniq / total
    mean_title = sum(len(r["title"].split()) for r in rows) / total
    biggest = max((len(v) for v in per_area.values()), default=0)
    smallest = min((len(per_area.get(a, [])) for a in areas), default=0)

    gates = spec.get("quality_gates", {})
    checks = [
        (f"every area has >= {gates.get('min_rows_per_area', 0)} rows", str(smallest),
         smallest >= gates.get("min_rows_per_area", 0)),
        (f"duplicate titles <= {100 * gates.get('max_duplicate_share', 1):.0f}%", f"{dup_share:.1%}",
         dup_share <= gates.get("max_duplicate_share", 1)),
        (f"mean title >= {gates.get('min_mean_title_words', 0)} words", f"{mean_title:.1f}",
         mean_title >= gates.get("min_mean_title_words", 0)),
        (f"no area above {100 * gates.get('max_single_area_share', 1):.0f}% of the rows",
         f"{biggest / total:.1%}", biggest / total <= gates.get("max_single_area_share", 1)),
    ]
    print("\nquality gates (areas.yaml)")
    for name, value, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:<46} actual {value}")
    if not all(ok for _, _, ok in checks):
        print("\n  A FAIL is information, not a crash. Too few rows in an area: raise --per-area. Many "
              "duplicates:\n  the prompt lacks variety - add domains or story_shapes in areas.yaml. Short "
              "titles: tighten the style rules.")
    return {"total": total, "per_area": {a: len(per_area.get(a, [])) for a in areas},
            "duplicate_share": dup_share}


# --------------------------------------------------------------------------- command line
def main(argv: Optional[List[str]] = None) -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

    p = argparse.ArgumentParser(prog="python -m agent2_ops.data.generate_stories",
                                description="Generate synthetic user stories per skill area.")
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--per-area", type=int, default=250, help="target rows per area")
    p.add_argument("--per-call", type=int, default=PER_CALL, help="stories per request")
    p.add_argument("--model", default=os.getenv("GENERATE_MODEL", DEFAULT_MODEL))
    p.add_argument("--sleep", type=float, default=0.0, help="seconds between calls, if rate limited")
    p.add_argument("--dry-run", action="store_true", help="print one prompt and stop")
    p.add_argument("--report", action="store_true", help="stats on what already exists, then stop")
    args = p.parse_args(argv)

    spec = load_areas()
    if args.report:
        report(args.out, spec)
        return

    seen, counts, titles = read_existing(args.out)
    pairs = plan_pairs(spec, args.per_area, counts, args.per_call)
    have = sum(counts.values())
    print(f"target {args.per_area} per area ({args.per_area * len(spec['areas'])} total) | "
          f"already have {have} | {len(pairs)} calls to make")

    if args.dry_run:
        area, domain, n = pairs[0] if pairs else (list(spec["areas"])[0], spec["domains"][0], args.per_call)
        prompt = build_prompt(spec, area, domain, n, titles.get(area, [])[-25:])
        print("\n" + "=" * 78 + f"\nPROMPT  ({area} / {domain})\n" + "=" * 78)
        print(prompt)
        print("=" * 78 + f"\n{len(prompt)} characters | model {args.model} | temperature {TEMPERATURE}")
        return

    if not pairs:
        print("nothing to do - every area is at target.")
        report(args.out, spec)
        return

    totals = generate(spec, pairs, groq_caller(args.model), args.model, args.out, seen, titles, args.sleep)
    print(f"\nkept {totals['kept']} | dropped: " +
          ", ".join(f"{k} {v}" for k, v in totals.items() if k not in ("kept", "failed_calls") and v) +
          (f" | {totals['failed_calls']} calls failed (re-run to retry)" if totals["failed_calls"] else ""))
    report(args.out, spec)


if __name__ == "__main__":
    main(sys.argv[1:])
