"""Feedback store for Agent 2: every review decision the team lead makes, kept in its own database.

WHY a database and not only the audit log
    agent2_ops/audit_log.jsonl is an append-only trail: perfect for "what did we change on Trello, who
    approved it, when". But you cannot query a text file. The skill matcher (M4) is retrained from the
    lead's decisions, so those decisions need columns, indexes and one frozen row per ticket.
    Both are kept: the JSONL stays the audit trail, this is the dataset.

WHY a separate file
    planpilot.db holds the user accounts. This holds the training feedback. A mistake here can never
    touch a login, and the feedback database can be copied, inspected or handed in on its own.
    Path: FEEDBACK_DB_PATH in .env (default: planpilot_feedback.db in the project root).

WHAT one row contains - everything needed to retrain M4 later, nothing that has to be looked up again:
    story_text         what the matcher read                 -> the model's input
    candidates         who was available, with their skills  -> the choices it had
    proposed_assignee  what M4 answered                      -> the model's prediction
    final_assignee     what the human approved               -> the label
    event_type         accepted | overridden | left_unassigned | no_proposal

Commands
    python -m agent2_ops.feedback init                 # create the database (also happens on first save)
    python -m agent2_ops.feedback stats                # counts per event + acceptance rates
    python -m agent2_ops.feedback list --limit 20      # the most recent decisions
    python -m agent2_ops.feedback export pairs.csv     # (story, chosen person, their skills) for Track B
"""
import argparse
import csv
import json
import logging
import os
import sqlite3
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence

log = logging.getLogger(__name__)

DEFAULT_PATH = "planpilot_feedback.db"

# event_type values. Keeping them apart matters: "M4 was wrong" and "M4 was not confident enough to
# answer" are different failures and are fixed in different ways (better model vs better threshold).
ACCEPTED = "accepted"                # the lead kept the person M4 proposed
OVERRIDDEN = "overridden"            # the lead gave the story to somebody else   <- the correction
LEFT_UNASSIGNED = "left_unassigned"  # nobody holds the story (M4 was below MATCH_MIN_CONFIDENCE)
NO_PROPOSAL = "no_proposal"          # a human chose without M4 ever proposing (manual plan)

SCHEMA = """
CREATE TABLE IF NOT EXISTS feedback (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at        TEXT    NOT NULL,
    project_id        TEXT    NOT NULL,   -- board name the plan was written to
    ticket_key        TEXT    NOT NULL,   -- idempotency key of the ticket
    story_title       TEXT    NOT NULL,
    story_text        TEXT    NOT NULL,   -- "epic. title. description": exactly what the matcher scored
    points            INTEGER NOT NULL,
    candidates        TEXT    NOT NULL,   -- JSON list: [{name, skills, capacity_points, current_load}]
    proposed_assignee TEXT,               -- what M4 proposed (NULL = it proposed nobody)
    confidence        REAL,               -- M4's similarity for the proposed person
    final_assignee    TEXT,               -- what the lead approved          <- the training label
    proposed_sprint   INTEGER,
    final_sprint      INTEGER,
    event_type        TEXT    NOT NULL,
    model_version     TEXT    NOT NULL,   -- which matcher made the proposal
    approved_by       TEXT    NOT NULL,   -- the human who approved
    reviewed          INTEGER NOT NULL DEFAULT 1   -- 1 = a human saw this row; only these are trained on
);
CREATE INDEX IF NOT EXISTS idx_feedback_project ON feedback(project_id);
CREATE INDEX IF NOT EXISTS idx_feedback_event ON feedback(event_type);
CREATE INDEX IF NOT EXISTS idx_feedback_created ON feedback(created_at);
"""

COLUMNS = ("created_at", "project_id", "ticket_key", "story_title", "story_text", "points", "candidates",
           "proposed_assignee", "confidence", "final_assignee", "proposed_sprint", "final_sprint",
           "event_type", "model_version", "approved_by")

INSERT = (f"INSERT INTO feedback ({', '.join(COLUMNS)}) "
          f"VALUES ({', '.join(':' + c for c in COLUMNS)})")


def db_path() -> str:
    return os.getenv("FEEDBACK_DB_PATH", DEFAULT_PATH)


@contextmanager
def connect():
    """`with connect() as conn:` commits on success and always closes (Windows locks the file otherwise)."""
    conn = sqlite3.connect(db_path())
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init() -> str:
    """Create the table and its indexes if they do not exist yet. Safe to call on every start."""
    with connect() as conn:
        conn.executescript(SCHEMA)
    return db_path()


# --------------------------------------------------------------------------- building the rows
def _event_type(proposed: Optional[str], final: Optional[str]) -> str:
    if final is None:
        return LEFT_UNASSIGNED
    if proposed is None:
        return NO_PROPOSAL
    return ACCEPTED if proposed == final else OVERRIDDEN


def _candidates_json(members: Sequence[Any]) -> str:
    """The team as the matcher saw it. A label ("the lead picked Alice") is useless without the choices."""
    return json.dumps(
        [{"name": m.name, "skills": list(m.skills), "capacity_points": m.capacity_points,
          "current_load": m.current_load} for m in members],
        ensure_ascii=False,
    )


def rows_from_review(tickets: Sequence[Any], stories: Sequence[Dict], members: Sequence[Any],
                     project_id: str, approved_by: str, model_version: str) -> List[Dict]:
    """One row per ticket - accepted ones included.

    Saving only the corrections would teach a model that it is always wrong: the accepted rows are the
    positive examples and there are normally many more of them.
    """
    text = {s["title"]: f'{s["epic"]}. {s["title"]}. {s["description"]}'.strip() for s in stories}
    candidates = _candidates_json(members)
    now = datetime.now(timezone.utc).isoformat()
    rows = []
    for t in tickets:
        proposed = getattr(t, "proposed_assignee", None)
        rows.append({
            "created_at": now,
            "project_id": project_id or "unknown",
            "ticket_key": t.key,
            "story_title": t.title,
            "story_text": text.get(t.title, t.title),
            "points": int(t.points),
            "candidates": candidates,
            "proposed_assignee": proposed,
            "confidence": float(getattr(t, "confidence", 0.0) or 0.0),
            "final_assignee": t.assignee,
            "proposed_sprint": getattr(t, "proposed_sprint", None),
            "final_sprint": int(t.sprint),
            "event_type": _event_type(proposed, t.assignee),
            "model_version": model_version or "unknown",
            "approved_by": approved_by or "unknown",
        })
    return rows


# --------------------------------------------------------------------------- writing
def save(rows: List[Dict]) -> int:
    """Insert the rows. NEVER raises: a locked database must not break a Trello write."""
    if not rows:
        return 0
    try:
        init()
        with connect() as conn:
            conn.executemany(INSERT, rows)
        return len(rows)
    except Exception as e:  # database locked, disk full, schema changed by hand, ...
        log.warning("feedback not saved (%s): %s", type(e).__name__, e)
        return 0


def save_review(tickets: Sequence[Any], stories: Sequence[Dict], members: Sequence[Any],
                project_id: str, approved_by: str, model_version: str) -> int:
    """Build and store the rows for one approved plan. Returns how many were saved (0 on any problem)."""
    try:
        rows = rows_from_review(tickets, stories, members, project_id, approved_by, model_version)
    except Exception as e:
        log.warning("feedback rows could not be built (%s): %s", type(e).__name__, e)
        return 0
    return save(rows)


# --------------------------------------------------------------------------- reading
def stats() -> Dict[str, Any]:
    """What a text file cannot answer in one line: how much of M4's proposal the leads actually kept."""
    try:
        init()
        with connect() as conn:
            by_event = {r["event_type"]: r["n"] for r in
                        conn.execute("SELECT event_type, COUNT(*) AS n FROM feedback GROUP BY event_type")}
            row = conn.execute(
                "SELECT COUNT(*) AS total,"
                " COUNT(DISTINCT project_id) AS projects,"
                " MAX(created_at) AS last_at,"
                # AVG ignores NULL, so CASE -> NULL is how a row is left out of the average.
                # (Written this way instead of FILTER(WHERE ...), which needs SQLite >= 3.30.)
                " AVG(CASE WHEN proposed_assignee IS NULL OR final_assignee IS NULL THEN NULL"
                "          WHEN proposed_assignee = final_assignee THEN 1.0 ELSE 0.0 END)"
                "   AS assignee_acceptance_rate,"
                " AVG(CASE WHEN proposed_sprint IS NULL THEN NULL"
                "          WHEN proposed_sprint = final_sprint THEN 1.0 ELSE 0.0 END)"
                "   AS sprint_acceptance_rate"
                " FROM feedback").fetchone()
    except Exception as e:
        log.warning("feedback stats unavailable (%s): %s", type(e).__name__, e)
        return {"database": db_path(), "error": str(e)}

    def pct(v):
        return round(float(v), 3) if v is not None else None

    return {
        "database": db_path(),
        "total_rows": row["total"],
        "projects": row["projects"],
        "last_at": row["last_at"],
        "by_event": by_event,
        "assignee_acceptance_rate": pct(row["assignee_acceptance_rate"]),
        "sprint_acceptance_rate": pct(row["sprint_acceptance_rate"]),
        "trainable_rows": by_event.get(ACCEPTED, 0) + by_event.get(OVERRIDDEN, 0),
    }


def recent(limit: int = 20) -> List[Dict]:
    init()
    with connect() as conn:
        return [dict(r) for r in conn.execute(
            "SELECT created_at, project_id, story_title, proposed_assignee, final_assignee,"
            " confidence, event_type, model_version FROM feedback"
            " ORDER BY id DESC LIMIT ?", (limit,))]


def training_pairs(min_rows: int = 0) -> List[Dict]:
    """(story text, the person the human chose, that person's skills) - the input of a future M4 retrain.

    Only reviewed rows where somebody was actually chosen. `min_rows` returns [] below that count, which is
    the proposal's "minimum sample size before retraining" guard.
    """
    init()
    with connect() as conn:
        rows = [dict(r) for r in conn.execute(
            "SELECT story_text, final_assignee, candidates, event_type, model_version, points"
            " FROM feedback WHERE reviewed = 1 AND final_assignee IS NOT NULL ORDER BY id")]
    if len(rows) < min_rows:
        log.info("only %d reviewed pairs (minimum %d): not enough to retrain", len(rows), min_rows)
        return []
    out = []
    for r in rows:
        team = json.loads(r["candidates"])
        chosen = next((m for m in team if m["name"] == r["final_assignee"]), None)
        out.append({
            "story_text": r["story_text"],
            "assignee": r["final_assignee"],
            "assignee_skills": ", ".join(chosen["skills"]) if chosen else "",
            "other_members": [m["name"] for m in team if m["name"] != r["final_assignee"]],
            "event_type": r["event_type"],
            "model_version": r["model_version"],
            "points": r["points"],
        })
    return out


def export_pairs(path: str) -> int:
    pairs = training_pairs()
    fields = ["story_text", "assignee", "assignee_skills", "event_type", "model_version", "points"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(pairs)
    return len(pairs)


# --------------------------------------------------------------------------- command line
def _cli(argv: Optional[List[str]] = None) -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

    p = argparse.ArgumentParser(prog="python -m agent2_ops.feedback")
    sub = p.add_subparsers(dest="cmd")
    sub.add_parser("init", help="create the database")
    sub.add_parser("stats", help="counts per event and acceptance rates")
    lst = sub.add_parser("list", help="the most recent decisions")
    lst.add_argument("--limit", type=int, default=20)
    exp = sub.add_parser("export", help="write the training pairs to a CSV")
    exp.add_argument("path")
    args = p.parse_args(argv)

    if args.cmd == "init" or args.cmd is None:
        print(f"feedback database ready: {init()}")
        if args.cmd is None:
            print(json.dumps(stats(), indent=2))
        return
    if args.cmd == "stats":
        print(json.dumps(stats(), indent=2))
    elif args.cmd == "list":
        rows = recent(args.limit)
        if not rows:
            print(f"no feedback yet in {db_path()} (approve a plan first)")
            return
        print(f"{'event':<16}{'proposed':<14}{'final':<14}{'conf':>6}  story")
        for r in rows:
            proposed = r["proposed_assignee"] or "-"
            final = r["final_assignee"] or "-"
            print(f"{r['event_type']:<16}{proposed:<14}{final:<14}"
                  f"{r['confidence'] or 0:>6.2f}  {r['story_title'][:60]}")
    elif args.cmd == "export":
        print(f"wrote {export_pairs(args.path)} pairs to {args.path}")


if __name__ == "__main__":
    _cli(sys.argv[1:])
