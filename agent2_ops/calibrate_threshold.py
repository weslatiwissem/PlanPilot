"""B6 - choose MATCH_MIN_CONFIDENCE from data instead of guessing it.

THE PROBLEM
    matcher.py assigns a story only when the similarity clears MATCH_MIN_CONFIDENCE, otherwise the ticket
    is flagged needs_human. The default, 0.15, was never measured, and it was inherited from the frozen
    model. Fine-tuning reshapes the vector space, so the ranking improves while the absolute numbers move:
    a correct match at 0.130 with a 6:1 margin over the runner-up is now rejected by a 0.15 line.

WHAT IT MEASURES
    For every candidate threshold, on stories the model has never seen:
        coverage   share of stories that get an assignee at all
        precision  of those assigned, the share given to the right area
    There is no "best" point - it is a trade-off, and this prints the curve so the choice is made with
    eyes open and can be defended.

THREE RULES, NOT ONE
    absolute   assign when  best >= t                 (what matcher.py does today)
    margin     assign when  best - runner_up >= t
    ratio      assign when  best / runner_up >= t
    The runner-up is always the best profile of a DIFFERENT area, so the rules measure "how much better is
    the winning area", not "how much better is one of its three phrasings".
    Why it matters: a member who lists "springboot, jpa" scores lower in absolute terms than one who lists
    "react, css", for the same quality of match. An absolute cut therefore penalises short or unusual skill
    lists. A relative rule does not. The tables show whether that is true on your data.

HONEST METHOD
    The threshold is CHOSEN on the validation split and then CHECKED on the test split. Choosing it on test
    would be fitting to the set used to report the result.

RUN IT
    python -m agent2_ops.calibrate_threshold
    python -m agent2_ops.calibrate_threshold --model models/matcher_ft --target-precision 0.90
    python -m agent2_ops.calibrate_threshold --skills train      # score against the training skill texts
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from agent2_ops.train_matcher import (_unit, encoder_for, load_areas, load_model, load_split,
                                      probe_texts, skill_texts)

SAVE_DIR = "models/matcher_ft"
RULES = ("absolute", "margin", "ratio")
# Floor for the runner-up in the ratio rule. A similarity below this is noise, and dividing by it would
# produce ratios in the thousands and a meaningless grid.
RUNNER_FLOOR = 0.01
MAX_RATIO = 5.0     # beyond "five times the next area" the rule stops discriminating
GRID_POINTS = 13


# --------------------------------------------------------------------------- scoring
def profile_list(area_texts: Dict[str, List[str]], areas: List[str]) -> List[Tuple[str, str]]:
    """(area, profile text) - every skill string treated as one candidate "member"."""
    return [(a, t) for a in areas for t in area_texts[a]]


def best_and_runner_up(encode: Callable[[List[str]], np.ndarray], rows: List[dict],
                       profiles: List[Tuple[str, str]]) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Per story: the best similarity, the best similarity among OTHER areas, and the winning area."""
    story_vecs = _unit(np.asarray(encode([r["text"] for r in rows]), dtype=np.float32))
    prof_vecs = _unit(np.asarray(encode([t for _, t in profiles]), dtype=np.float32))
    sims = story_vecs @ prof_vecs.T
    prof_areas = np.array([a for a, _ in profiles])

    best = sims.max(axis=1)
    winner = prof_areas[sims.argmax(axis=1)]
    runner = np.zeros(len(rows), dtype=np.float32)
    for i in range(len(rows)):
        other = sims[i][prof_areas != winner[i]]
        runner[i] = other.max() if other.size else 0.0
    return best, runner, list(winner)


def rule_scores(rule: str, best: np.ndarray, runner: np.ndarray) -> np.ndarray:
    if rule == "absolute":
        return best
    if rule == "margin":
        return best - runner
    return np.minimum(best / np.maximum(runner, RUNNER_FLOOR), MAX_RATIO)


def curve(scores: np.ndarray, correct: np.ndarray, grid: np.ndarray) -> List[dict]:
    out = []
    for t in grid:
        keep = scores >= t
        n = int(keep.sum())
        out.append({"threshold": float(t), "assigned": n,
                    "coverage": float(n / len(scores)),
                    "precision": float(correct[keep].mean()) if n else float("nan")})
    return out


def grid_for(rule: str, scores: np.ndarray) -> np.ndarray:
    lo, hi = float(np.min(scores)), float(np.percentile(scores, 98))
    if rule == "ratio":
        lo = 1.0
        hi = min(max(float(np.percentile(scores, 90)), 1.2), MAX_RATIO)
    if hi <= lo:
        hi = lo + 1e-3
    return np.linspace(lo, hi, GRID_POINTS)


def pick(points: List[dict], target: float) -> Optional[dict]:
    """The lowest threshold reaching the precision target - the most coverage at the quality you asked for."""
    ok = [p for p in points if p["precision"] == p["precision"] and p["precision"] >= target
          and p["coverage"] > 0]
    return min(ok, key=lambda p: p["threshold"]) if ok else None


# --------------------------------------------------------------------------- output
def print_curve(rule: str, points: List[dict], current: Optional[float] = None) -> None:
    print(f"\n{rule}")
    print(f"  {'threshold':>10}{'assigned':>10}{'coverage':>10}{'precision':>11}")
    for p in points:
        mark = ""
        if current is not None and abs(p["threshold"] - current) < (points[1]["threshold"] -
                                                                   points[0]["threshold"]) / 2:
            mark = "   <- current setting"
        prec = f"{p['precision']:.3f}" if p["precision"] == p["precision"] else "   n/a"
        print(f"  {p['threshold']:>10.3f}{p['assigned']:>10}{p['coverage']:>10.1%}{prec:>11}{mark}")


def main(argv: Optional[List[str]] = None) -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

    p = argparse.ArgumentParser(prog="python -m agent2_ops.calibrate_threshold")
    p.add_argument("--model", default=SAVE_DIR)
    p.add_argument("--data-dir", default="data/processed")
    p.add_argument("--skills", choices=["probe", "train"], default="probe",
                   help="probe = skill texts never seen in training, the production case (default)")
    p.add_argument("--target-precision", type=float, default=0.90)
    p.add_argument("--current", type=float, default=0.15, help="the value in .env today, for comparison")
    p.add_argument("--out", default="reports/m4_threshold_calibration.json")
    args = p.parse_args(argv)

    spec = load_areas()
    areas = sorted(spec["areas"])
    area_texts = probe_texts(spec) if args.skills == "probe" else skill_texts(spec)
    profiles = profile_list(area_texts, areas)

    val_rows, test_rows = load_split("val", args.data_dir), load_split("test", args.data_dir)
    model = load_model(args.model)
    encode = encoder_for(model)
    print(f"model {args.model} | {len(profiles)} candidate profiles ({args.skills} skill texts)")
    print(f"choosing on val ({len(val_rows)} stories), checking on test ({len(test_rows)} stories)")

    data = {}
    for name, rows in (("val", val_rows), ("test", test_rows)):
        best, runner, winner = best_and_runner_up(encode, rows, profiles)
        correct = np.array([w == r["area"] for w, r in zip(winner, rows)])
        data[name] = {"best": best, "runner": runner, "correct": correct, "n": len(rows)}
        print(f"  {name}: ranking accuracy with no threshold = {correct.mean():.3f} "
              f"(similarity range {best.min():.3f} - {best.max():.3f})")

    chosen: Dict[str, dict] = {}
    report: Dict[str, dict] = {}
    for rule in RULES:
        v = rule_scores(rule, data["val"]["best"], data["val"]["runner"])
        points = curve(v, data["val"]["correct"], grid_for(rule, v))
        print_curve(rule, points, args.current if rule == "absolute" else None)
        best_point = pick(points, args.target_precision)
        report[rule] = {"val_curve": points, "chosen": best_point}
        if best_point:
            t = best_point["threshold"]
            s_test = rule_scores(rule, data["test"]["best"], data["test"]["runner"])
            keep = s_test >= t
            held = {"threshold": t, "coverage": float(keep.mean()),
                    "precision": float(data["test"]["correct"][keep].mean()) if keep.any() else float("nan")}
            report[rule]["test_at_chosen"] = held
            chosen[rule] = held
            print(f"  -> chosen on val: {t:.3f} (coverage {best_point['coverage']:.1%}, "
                  f"precision {best_point['precision']:.3f})")
            print(f"     checked on test: coverage {held['coverage']:.1%}, precision {held['precision']:.3f}")
        else:
            print(f"  -> no threshold reaches precision {args.target_precision:.2f} on val")

    print(f"\n{'='*74}\nRECOMMENDATION (target precision {args.target_precision:.2f} on unseen stories)")
    if "absolute" in chosen:
        t = chosen["absolute"]["threshold"]
        print(f"\n  Put this in .env - it needs no code change:\n      MATCH_MIN_CONFIDENCE={t:.3f}")
        print(f"  On the test split that assigns {chosen['absolute']['coverage']:.0%} of stories at "
              f"{chosen['absolute']['precision']:.0%} precision;\n  the rest are flagged needs_human, as the "
              f"proposal requires.")
    else:
        print("\n  No absolute threshold reaches the target. Lower --target-precision, or use a relative "
              "rule below.")

    better = [r for r in ("margin", "ratio") if r in chosen and "absolute" in chosen
              and chosen[r]["coverage"] > chosen["absolute"]["coverage"] + 0.02]
    if better:
        r = max(better, key=lambda x: chosen[x]["coverage"])
        print(f"\n  WORTH REPORTING: the '{r}' rule reaches the same precision target while assigning "
              f"{chosen[r]['coverage']:.0%}\n  of stories against {chosen['absolute']['coverage']:.0%} for the "
              f"absolute rule. An absolute cut penalises members who\n  list few or unusual skills, because "
              f"their similarity is lower for the same quality of match.\n  Implementing it is a few lines in "
              f"matcher.assign(); the evidence is in {args.out}.")
    elif "absolute" in chosen:
        print("\n  The relative rules do not beat the absolute one here, so matcher.py needs no change "
              "beyond the value above.")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(
        {"model": args.model, "skills": args.skills, "target_precision": args.target_precision,
         "n_val": data["val"]["n"], "n_test": data["test"]["n"],
         "ranking_accuracy": {k: float(v["correct"].mean()) for k, v in data.items()},
         "rules": report}, indent=2), encoding="utf-8")
    print(f"\nfull curves: {args.out}")


if __name__ == "__main__":
    main(sys.argv[1:])
