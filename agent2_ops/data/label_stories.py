"""B2 - label the story corpus with skill areas, using a free LLM (Groq).

WHY
    M4 has no trained model: matcher.py downloads all-MiniLM-L6-v2 and uses it unchanged, so there is no
    answer to "what was it trained on?". Training needs labels, and nobody is going to label 23,000 issues
    by hand. A large model labels them instead, and a small model is trained on those labels - the labels
    are checked on a sample first (B3).
    Terms for the report: LLM-as-annotator (the labelling) and knowledge distillation (training a small
    model on a big model's output).

WHAT IT PRODUCES
    data/processed/labels.csv - one row per story:
        id, project, title, description, storypoint, split_mark, text, area, model, label_set_id, labelled_at
    `area` is one of the areas in areas.yaml, or "unclear" (dropped later in B4).

HOW THE PROMPT IS BUILT
    Entirely from agent2_ops/data/areas.yaml: the descriptions, includes/excludes, examples, the global
    labelling rules and the tie-breakers. Change the YAML and the labelling changes - no code edit, and
    every row records which `label_set_id` produced it.

RUN IT
    pip install groq                      # add to requirements.txt as well
    # .env:  GROQ_API_KEY=gsk_...
    python -m agent2_ops.data.label_stories --limit 500          # the pilot
    python -m agent2_ops.data.label_stories --limit 4000         # the full run, resumes where it stopped
    python -m agent2_ops.data.label_stories --dry-run            # print the prompt, call nothing
    python -m agent2_ops.data.label_stories --report             # stats on what is already labelled

SAFE TO INTERRUPT
    Every batch is appended as soon as it returns, and rows already labelled are skipped on the next run.
    Ctrl-C costs you at most the batch in flight.
"""
import argparse
import csv
import hashlib
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import yaml

AREAS_FILE = Path(__file__).with_name("areas.yaml")
DEFAULT_DATA_DIR = "data/raw/storypoints"
DEFAULT_OUT = "data/processed/labels.csv"
DEFAULT_MODEL = "openai/gpt-oss-20b"   # strict json_schema support; free-tier friendly

BATCH = 20                 # stories per request: fewer calls, and still a short answer per story
MAX_TEXT_CHARS = 600       # what the labeller sees per story
MAX_DESC_CHARS = 800       # what is stored
MAX_RETRIES = 5
FIELDS = ["id", "project", "title", "description", "storypoint", "split_mark",
          "text", "area", "model", "label_set_id", "labelled_at"]

SYSTEM = ("You are a senior engineering manager sorting software work items by the kind of engineer who "
          "would do them. Be consistent and literal. Follow the rules exactly.")


# --------------------------------------------------------------------------- areas.yaml
def load_areas(path: Path = AREAS_FILE) -> dict:
    with open(path, encoding="utf-8") as f:
        spec = yaml.safe_load(f)
    for key in ("areas", "labelling_rules", "tie_breakers", "unclear_label", "label_set_id"):
        if key not in spec:
            raise ValueError(f"{path.name} is missing '{key}'")
    return spec


def allowed_labels(spec: dict) -> List[str]:
    return list(spec["areas"]) + [spec["unclear_label"]]


# --------------------------------------------------------------------------- the prompt
def build_instructions(spec: dict) -> str:
    """The fixed part of the prompt. Built from the YAML so the two can never drift apart."""
    out = ["Sort each work item into exactly ONE area.", "", "RULES"]
    out += [f"{i}. {r.strip()}" for i, r in enumerate(spec["labelling_rules"], 1)]
    out += ["", "AREAS"]
    for name, a in spec["areas"].items():
        out.append(f"\n[{name}] {a['description'].strip()}")
        out.append("  counts as: " + "; ".join(a["includes"]))
        out.append("  does NOT count: " + "; ".join(a["excludes"]))
        out.append("  for example: " + " | ".join(f'"{e}"' for e in a["examples"]))
    out += ["", f"[{spec['unclear_label']}] Too short, too vague, or not software work. "
                "Use it instead of guessing.", "", "BORDERLINE CASES"]
    out += [f"- {t['case']} -> {t['answer']} ({t['reason'].strip()})" for t in spec["tie_breakers"]]
    out += ["", "Answer with one verdict per id, using the ids given, and no other text."]
    return "\n".join(out)


def build_batch_prompt(instructions: str, batch: List[dict]) -> str:
    items = "\n".join(f"{i}. {row['text']}" for i, row in enumerate(batch))
    return f"{instructions}\n\nWORK ITEMS\n{items}"


def response_schema(spec: dict) -> dict:
    """Strict JSON schema. The enum is what guarantees a valid area: the model cannot invent one."""
    return {
        "name": "area_labels",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "labels": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "integer"},
                            "area": {"type": "string", "enum": allowed_labels(spec)},
                        },
                        "required": ["id", "area"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["labels"],
            "additionalProperties": False,
        },
    }


# --------------------------------------------------------------------------- loading the corpus
def _clean(value, limit: Optional[int] = None) -> str:
    text = " ".join(str(value or "").split())
    return text[:limit] if limit else text


def story_id(project: str, title: str, description: str) -> str:
    """Stable across runs and row order, so resuming never re-labels or duplicates a story."""
    return hashlib.sha1(f"{project}|{title}|{description}".encode("utf-8")).hexdigest()[:16]


def load_corpus(data_dir: str = DEFAULT_DATA_DIR) -> List[dict]:
    """Read every project CSV. Deliberately independent of agent1_scoping.index_stories: importing it
    pulls in chromadb (and its Windows import-order rule), which this script has no use for."""
    files = sorted(Path(data_dir).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files in {data_dir}. Run `dvc pull` first.")
    rows, seen = [], set()
    for path in files:
        project = path.stem
        with open(path, encoding="utf-8", errors="replace", newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                continue
            cols = {c.strip().lower(): c for c in reader.fieldnames}
            if "title" not in cols:
                raise ValueError(f"{path.name}: no 'title' column; found {reader.fieldnames}")
            for raw in reader:
                title = _clean(raw.get(cols["title"]))
                if len(title) < 3:
                    continue
                description = _clean(raw.get(cols.get("description", ""), ""), MAX_DESC_CHARS)
                sid = story_id(project, title, description)
                if sid in seen:          # the corpus does contain repeated issues
                    continue
                seen.add(sid)
                rows.append({
                    "id": sid,
                    "project": project,
                    "title": title,
                    "description": description,
                    "storypoint": _clean(raw.get(cols.get("storypoint", ""), "")),
                    "split_mark": _clean(raw.get(cols.get("split_mark", ""), "")),
                    "text": _clean(f"{title}. {description}", MAX_TEXT_CHARS),
                })
    return rows


def stratified_sample(rows: List[dict], limit: Optional[int], seed: int = 42) -> List[dict]:
    """Take `limit` rows spread evenly over the projects, not the first N of one file.

    A pilot taken from a single project would say nothing about the others, and the split in B4 is by
    project - so every project has to be represented here.
    """
    if not limit or limit >= len(rows):
        return rows
    by_project: Dict[str, List[dict]] = {}
    for r in rows:
        by_project.setdefault(r["project"], []).append(r)
    rng = random.Random(seed)
    for group in by_project.values():
        rng.shuffle(group)
    out, order = [], sorted(by_project)
    while len(out) < limit:
        added = False
        for project in order:            # round robin: one from each project in turn
            group = by_project[project]
            if group:
                out.append(group.pop())
                added = True
                if len(out) == limit:
                    break
        if not added:
            break
    return out


# --------------------------------------------------------------------------- resume
def already_labelled(out_path: str) -> set:
    p = Path(out_path)
    if not p.exists():
        return set()
    with open(p, encoding="utf-8", newline="") as f:
        return {row["id"] for row in csv.DictReader(f) if row.get("id")}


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
    """Returns call(prompt, schema) -> raw JSON string. Imported lazily so --dry-run needs no SDK."""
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
            temperature=0,            # same input -> same labels, so a re-run is reproducible
        )
        return resp.choices[0].message.content

    return call


def parse_batch(raw: str, batch: List[dict], valid: List[str]) -> Tuple[List[dict], List[str]]:
    """(labels for this batch, problems). A row the model skipped or mislabelled is DROPPED, never guessed."""
    problems: List[str] = []
    try:
        data = json.loads(raw)
    except (TypeError, json.JSONDecodeError) as e:
        return [], [f"answer was not JSON: {e}"]
    verdicts = {}
    for item in data.get("labels", []):
        try:
            idx, area = int(item["id"]), str(item["area"]).strip().lower()
        except (KeyError, TypeError, ValueError):
            problems.append(f"malformed verdict: {item!r}")
            continue
        if area not in valid:                       # the enum should prevent this; belt and braces
            problems.append(f"unknown area {area!r} for id {idx}")
            continue
        verdicts[idx] = area
    out = []
    for i, row in enumerate(batch):
        if i not in verdicts:
            problems.append(f"no verdict for id {i} ({row['title'][:40]})")
            continue
        out.append({**row, "area": verdicts[i]})
    return out, problems


def label_batches(rows: List[dict], spec: dict, call: Callable[[str, dict], str], model: str,
                  out_path: str, batch_size: int = BATCH, sleep: float = 0.0) -> Dict[str, int]:
    """Label row by row in batches, appending after every successful call."""
    instructions = build_instructions(spec)
    schema = response_schema(spec)
    valid = allowed_labels(spec)
    stamp = {"model": model, "label_set_id": spec["label_set_id"]}
    done = failed = 0

    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        prompt = build_batch_prompt(instructions, batch)
        raw, error = None, None
        for attempt in range(MAX_RETRIES):
            try:
                raw = call(prompt, schema)
                break
            except Exception as e:                      # rate limit, timeout, 5xx
                error = e
                wait = min(60.0, 3 * (2 ** attempt)) + random.uniform(0, 1.5)
                print(f"  batch {start // batch_size + 1}: {type(e).__name__}, retry in {wait:.0f}s",
                      flush=True)
                time.sleep(wait)
        if raw is None:
            failed += len(batch)
            print(f"  batch {start // batch_size + 1}: GAVE UP ({error}). Re-run to retry these.",
                  flush=True)
            continue

        labelled, problems = parse_batch(raw, batch, valid)
        now = datetime.now(timezone.utc).isoformat()
        append_rows(out_path, [{**r, **stamp, "labelled_at": now} for r in labelled])
        done += len(labelled)
        failed += len(batch) - len(labelled)
        for p in problems[:3]:
            print(f"  note: {p}", flush=True)
        print(f"labelled {done}/{len(rows)}", flush=True)
        if sleep:
            time.sleep(sleep)
    return {"labelled": done, "skipped": failed}


# --------------------------------------------------------------------------- reporting
def report(out_path: str, spec: dict) -> dict:
    p = Path(out_path)
    if not p.exists():
        print(f"nothing labelled yet ({out_path})")
        return {}
    with open(p, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        print("the file is empty")
        return {}

    counts: Dict[str, int] = {}
    per_project: Dict[str, Dict[str, int]] = {}
    for r in rows:
        counts[r["area"]] = counts.get(r["area"], 0) + 1
        per_project.setdefault(r["project"], {}).setdefault(r["area"], 0)
        per_project[r["project"]][r["area"]] += 1

    total = len(rows)
    unclear = counts.get(spec["unclear_label"], 0)
    areas = list(spec["areas"])
    real = {a: counts.get(a, 0) for a in areas}
    biggest = max(real.values()) if real else 0

    print(f"\n{total} labelled rows from {len(per_project)} projects\n")
    print(f"{'area':<12}{'rows':>8}{'share':>9}")
    for a in areas + [spec["unclear_label"]]:
        n = counts.get(a, 0)
        print(f"{a:<12}{n:>8}{n / total:>8.1%}")
    print(f"\n{'project':<26}" + "".join(f"{a[:9]:>10}" for a in areas))
    for project in sorted(per_project):
        row = per_project[project]
        print(f"{project[:25]:<26}" + "".join(f"{row.get(a, 0):>10}" for a in areas))

    gates = spec.get("quality_gates", {})
    checks = [
        ("every area has >= %d rows" % gates.get("min_rows_per_area", 0),
         min(real.values()) if real else 0, min(real.values()) >= gates.get("min_rows_per_area", 0) if real else False),
        ("unclear share <= %.0f%%" % (100 * gates.get("max_unclear_share", 1)),
         unclear / total, unclear / total <= gates.get("max_unclear_share", 1)),
        ("no area above %.0f%% of the labelled rows" % (100 * gates.get("max_single_area_share", 1)),
         biggest / max(total - unclear, 1),
         biggest / max(total - unclear, 1) <= gates.get("max_single_area_share", 1)),
    ]
    print("\nquality gates (areas.yaml)")
    for name, value, ok in checks:
        shown = f"{value:.1%}" if isinstance(value, float) else str(value)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:<46} actual {shown}")
    if not all(ok for _, _, ok in checks):
        print("\n  A FAIL is not a crash: read it before training. Too few rows in an area means that area "
              "cannot be learned;\n  a high unclear share means the areas do not fit this data; heavy "
              "imbalance means report macro-F1, not accuracy.")
    return {"total": total, "counts": counts, "per_project": per_project}


# --------------------------------------------------------------------------- command line
def main(argv: Optional[List[str]] = None) -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

    p = argparse.ArgumentParser(prog="python -m agent2_ops.data.label_stories",
                                description="Label the story corpus with skill areas (Groq).")
    p.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--limit", type=int, default=500, help="rows to label in total (0 = everything)")
    p.add_argument("--batch", type=int, default=BATCH)
    p.add_argument("--model", default=os.getenv("LABEL_MODEL", DEFAULT_MODEL))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sleep", type=float, default=0.0, help="seconds between calls, if rate limited")
    p.add_argument("--dry-run", action="store_true", help="print the prompt for one batch and stop")
    p.add_argument("--report", action="store_true", help="stats on what is already labelled, then stop")
    args = p.parse_args(argv)

    spec = load_areas()
    if args.report:
        report(args.out, spec)
        return

    corpus = load_corpus(args.data_dir)
    projects = len({r["project"] for r in corpus})
    print(f"{len(corpus)} stories from {projects} projects in {args.data_dir}")

    done = already_labelled(args.out)
    wanted = stratified_sample(corpus, args.limit or None, args.seed)
    todo = [r for r in wanted if r["id"] not in done]
    print(f"target {len(wanted)} rows | already labelled {len(done)} | to do now {len(todo)}")

    if args.dry_run:
        prompt = build_batch_prompt(build_instructions(spec), todo[:args.batch] or corpus[:args.batch])
        print("\n" + "=" * 78 + "\nPROMPT (one batch)\n" + "=" * 78)
        print(prompt)
        print("=" * 78 + f"\n{len(prompt)} characters | model {args.model} | "
              f"labels allowed: {', '.join(allowed_labels(spec))}")
        return

    if not todo:
        print("nothing to do - every targeted row is already labelled.")
        report(args.out, spec)
        return

    print(f"model {args.model} | batches of {args.batch}\n")
    result = label_batches(todo, spec, groq_caller(args.model), args.model, args.out, args.batch, args.sleep)
    print(f"\ndone: {result['labelled']} labelled, {result['skipped']} skipped "
          f"(re-run the same command to retry the skipped ones)")
    report(args.out, spec)


if __name__ == "__main__":
    main(sys.argv[1:])
