"""Tests for the Agent 2 feedback store (agent2_ops/feedback.py).

Offline: no Gemini, no Trello, no network. Every test writes to its own temporary database file, so
running the suite never touches planpilot_feedback.db.

    pytest tests/test_feedback.py -v
"""
import json

import pytest

from agent2_ops import feedback
from orchestrator.schemas import Member, Ticket

MEMBERS = [
    Member(name="Alice", skills=["backend", "python", "api"], capacity_points=10),
    Member(name="Bob", skills=["frontend", "react", "ui"], capacity_points=10),
    Member(name="Chloe", skills=["testing", "qa", "ci"], capacity_points=8),
]

STORIES = [
    {"title": "Reset password", "description": "Send a reset link by email.", "epic": "Auth", "points": 5},
    {"title": "Fix nav bar", "description": "The mobile nav overlaps the logo.", "epic": "UI", "points": 2},
    {"title": "Export report", "description": "Download the sprint report as PDF.", "epic": "Reports", "points": 3},
]


def _ticket(title, points, sprint, assignee, proposed_assignee, confidence=0.5, proposed_sprint=None):
    return Ticket(key=f"k-{title}", title=title, epic="E", points=points, sprint=sprint,
                  assignee=assignee, proposed_assignee=proposed_assignee, confidence=confidence,
                  proposed_sprint=proposed_sprint if proposed_sprint is not None else sprint)


@pytest.fixture()
def db(tmp_path, monkeypatch):
    """Point the module at a throw-away database for this test only."""
    monkeypatch.setenv("FEEDBACK_DB_PATH", str(tmp_path / "feedback.db"))
    feedback.init()
    return tmp_path / "feedback.db"


@pytest.fixture()
def tickets():
    return [
        _ticket("Reset password", 5, 1, "Alice", "Alice", 0.71),   # kept       -> accepted
        _ticket("Fix nav bar", 2, 1, "Alice", "Bob", 0.22),        # changed    -> overridden
        _ticket("Export report", 3, 2, None, None, 0.08),          # nobody     -> left_unassigned
    ]


# --------------------------------------------------------------------------- the three event types
def test_every_ticket_is_saved_with_the_right_event_type(db, tickets):
    saved = feedback.save_review(tickets, STORIES, MEMBERS, "Demo Board", "ines", "embeddings:all-MiniLM-L6-v2")
    assert saved == 3  # accepted rows are kept too, not only the corrections

    with feedback.connect() as conn:
        rows = {r["story_title"]: dict(r) for r in conn.execute("SELECT * FROM feedback")}
    assert rows["Reset password"]["event_type"] == feedback.ACCEPTED
    assert rows["Fix nav bar"]["event_type"] == feedback.OVERRIDDEN
    assert rows["Export report"]["event_type"] == feedback.LEFT_UNASSIGNED


def test_a_human_choice_without_any_proposal_is_not_counted_as_agreement(db):
    manual = [_ticket("Reset password", 5, 1, "Alice", None, 0.0)]
    feedback.save_review(manual, STORIES, MEMBERS, "Demo Board", "ines", "human-edited")
    with feedback.connect() as conn:
        assert conn.execute("SELECT event_type FROM feedback").fetchone()[0] == feedback.NO_PROPOSAL


# --------------------------------------------------------------------------- what a row has to contain
def test_the_row_keeps_the_matcher_input_and_the_choices_it_had(db, tickets):
    feedback.save_review(tickets, STORIES, MEMBERS, "Demo Board", "ines", "v1")
    with feedback.connect() as conn:
        row = conn.execute("SELECT * FROM feedback WHERE story_title = 'Reset password'").fetchone()

    # the text the matcher actually scored, not just the title
    assert row["story_text"] == "Auth. Reset password. Send a reset link by email."
    # the whole team, so the label "Alice" still means something when retraining
    team = json.loads(row["candidates"])
    assert [m["name"] for m in team] == ["Alice", "Bob", "Chloe"]
    assert team[0]["skills"] == ["backend", "python", "api"]
    assert row["model_version"] == "v1" and row["approved_by"] == "ines"


def test_a_moved_sprint_is_recorded(db):
    moved = [_ticket("Reset password", 5, 2, "Alice", "Alice", 0.7, proposed_sprint=1)]
    feedback.save_review(moved, STORIES, MEMBERS, "Demo Board", "ines", "v1")
    with feedback.connect() as conn:
        row = conn.execute("SELECT proposed_sprint, final_sprint FROM feedback").fetchone()
    assert (row["proposed_sprint"], row["final_sprint"]) == (1, 2)


# --------------------------------------------------------------------------- the numbers for the report
def test_stats_report_the_acceptance_rate(db, tickets):
    feedback.save_review(tickets, STORIES, MEMBERS, "Demo Board", "ines", "v1")
    s = feedback.stats()
    assert s["total_rows"] == 3 and s["projects"] == 1
    assert s["by_event"] == {feedback.ACCEPTED: 1, feedback.OVERRIDDEN: 1, feedback.LEFT_UNASSIGNED: 1}
    # 2 tickets carried a proposal, 1 of them was kept -> 0.5. The unassigned one is left out.
    assert s["assignee_acceptance_rate"] == 0.5
    assert s["trainable_rows"] == 2


def test_stats_on_an_empty_database_do_not_crash(db):
    s = feedback.stats()
    assert s["total_rows"] == 0 and s["assignee_acceptance_rate"] is None


# --------------------------------------------------------------------------- reading it back
def test_training_pairs_give_the_story_and_the_chosen_persons_skills(db, tickets):
    feedback.save_review(tickets, STORIES, MEMBERS, "Demo Board", "ines", "v1")
    pairs = feedback.training_pairs()
    assert len(pairs) == 2  # the unassigned story cannot be a training pair: it has no label

    nav = next(p for p in pairs if "nav bar" in p["story_text"])
    assert nav["story_text"] == "UI. Fix nav bar. The mobile nav overlaps the logo."
    assert nav["assignee"] == "Alice"                      # the person the human chose
    assert nav["assignee_skills"] == "backend, python, api"
    assert sorted(nav["other_members"]) == ["Bob", "Chloe"]  # the options that were rejected


def test_the_minimum_sample_size_guard_returns_nothing(db, tickets):
    feedback.save_review(tickets, STORIES, MEMBERS, "Demo Board", "ines", "v1")
    assert feedback.training_pairs(min_rows=50) == []   # not enough reviewed pairs to retrain


def test_export_writes_a_csv(db, tickets, tmp_path):
    feedback.save_review(tickets, STORIES, MEMBERS, "Demo Board", "ines", "v1")
    out = tmp_path / "pairs.csv"
    assert feedback.export_pairs(str(out)) == 2
    lines = out.read_text(encoding="utf-8").strip().splitlines()
    assert lines[0].startswith("story_text,assignee,assignee_skills")
    assert len(lines) == 3  # header + 2 pairs


# --------------------------------------------------------------------------- it must never break a write
def test_a_broken_database_does_not_raise(tmp_path, monkeypatch, tickets):
    """A locked or unwritable database must cost us the feedback, never the Trello write."""
    monkeypatch.setenv("FEEDBACK_DB_PATH", str(tmp_path / "no_such_folder" / "x.db"))
    assert feedback.save_review(tickets, STORIES, MEMBERS, "Demo Board", "ines", "v1") == 0
