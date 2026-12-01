"""B5 - fine-tune the skill matcher (M4) and compare it against the baselines it has to beat.

THE QUESTION THIS ANSWERS
    "Why this model, compared to what, trained on what?" Today matcher.py downloads all-MiniLM-L6-v2 and
    uses it unchanged, so there is no answer. This trains it on PlanPilot's own task and measures the
    result against four predictors that need no training at all.

THE TASK, AS THE MATCHER ACTUALLY DOES IT
    matcher.py scores a story against a MEMBER'S SKILL TEXT, not against a class label. So the evaluation
    mirrors that: embed the story, embed every area's skill texts, and give the story to the area whose
    skill text it is closest to. That keeps the open vocabulary - a teammate who writes "quarkus" is
    compared as text, never looked up in a table.

HOW IT IS TRAINED
    Contrastive: pairs of (story, a skill text of ITS area) are pulled together, and
    MultipleNegativesRankingLoss treats the other items in the batch as negatives. You never write a
    negative pair by hand. Each story is paired with ALL of its area's skill texts by default, so the model
    sees it against a Django-flavoured, a Spring-flavoured and a Node-flavoured description of the same
    area: that is what stops it memorising one string as "the" backend text.

WHAT IS MEASURED
    accuracy and MACRO-F1 (macro, because an uneven area must not be hidden by a large one), per-area
    precision/recall/F1, a confusion matrix, and a 95% bootstrap interval resampling DOMAINS rather than
    rows - stories from one product are correlated, so rows are not independent. The same reasoning as
    board-level resampling in agent3_risk/eval_snapshots.py and the paired bootstrap in
    agent1_scoping/train_estimator.py.

RUN IT
    python -m agent2_ops.train_matcher --skip-frozen --baselines-only   # rules only, no torch needed
    python -m agent2_ops.train_matcher --baselines-only        # + the frozen models, still no training
    python -m agent2_ops.train_matcher                         # train, then compare everything
    python -m agent2_ops.train_matcher --epochs 2 --mlflow --save
    python -m agent2_ops.train_matcher --extra-models BAAI/bge-small-en-v1.5
"""
import argparse
import csv
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

AREAS_FILE = Path(__file__).with_name("data") / "areas.yaml"
DATA_DIR = "data/processed"
BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"   # what matcher.py serves today
SAVE_DIR = "models/matcher_ft"
EXPERIMENT = "planpilot-m4-matcher"
SEED = 42


# --------------------------------------------------------------------------- inputs
def load_areas(path: Path = AREAS_FILE) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def skill_texts(spec: dict) -> Dict[str, List[str]]:
    return {name: list(a["skill_texts"]) for name, a in spec["areas"].items()}


def probe_texts(spec: dict) -> Dict[str, List[str]]:
    """The skill texts the model has NEVER been trained on (areas.yaml: probe_skill_texts).

    Training uses only `skill_texts` - 12 strings in total, each seen about 130 times. Scoring against
    those same 12 answers "can it match these strings", which is not the production question: matcher.py
    builds the member side from the database (`_profile`: "Alice: backend, python, api, ..."), a string
    the model has never seen. These probes are that question, measured.
    """
    missing = [a for a, v in spec["areas"].items() if not v.get("probe_skill_texts")]
    if missing:
        raise SystemExit("areas.yaml has no 'probe_skill_texts' for: " + ", ".join(missing)
                         + "\n(add them, or run without --skills probe/both)")
    return {name: list(a["probe_skill_texts"]) for name, a in spec["areas"].items()}


def load_split(name: str, data_dir: str = DATA_DIR) -> List[dict]:
    path = Path(data_dir) / f"{name}.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found. Run: python -m agent2_ops.data.build_dataset")
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


# --------------------------------------------------------------------------- scoring
def score_matrix(encode: Callable[[List[str]], np.ndarray], texts: List[str],
                 area_texts: Dict[str, List[str]], areas: List[str], agg: str = "max") -> np.ndarray:
    """(n_stories, n_areas) cosine similarities, exactly the way matcher.py compares two pieces of text.

    `agg` folds an area's several skill texts into one score. "max": the story matches if it is close to
    ANY stack of that area (a Django story need not also look like Spring). "mean": stricter.
    """
    flat, owner = [], []
    for i, a in enumerate(areas):
        for t in area_texts[a]:
            flat.append(t)
            owner.append(i)
    owner_arr = np.asarray(owner)

    story_vecs = _unit(np.asarray(encode(texts), dtype=np.float32))
    skill_vecs = _unit(np.asarray(encode(flat), dtype=np.float32))
    sims = story_vecs @ skill_vecs.T                      # vectors are normalised -> dot == cosine

    out = np.zeros((len(texts), len(areas)), dtype=np.float32)
    for i in range(len(areas)):
        block = sims[:, owner_arr == i]
        out[:, i] = block.max(axis=1) if agg == "max" else block.mean(axis=1)
    return out


def _unit(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


def predict_from_scores(scores: np.ndarray, areas: List[str]) -> List[str]:
    return [areas[i] for i in scores.argmax(axis=1)]


# --------------------------------------------------------------------------- baselines
def baseline_random(rows: List[dict], areas: List[str], seed: int = SEED) -> List[str]:
    rng = random.Random(seed)
    return [rng.choice(areas) for _ in rows]


def baseline_majority(rows: List[dict], train: List[dict]) -> List[str]:
    top = Counter(r["area"] for r in train).most_common(1)[0][0]
    return [top] * len(rows)


def baseline_keywords(rows: List[dict], spec: dict, areas: List[str]) -> List[str]:
    """Word overlap with each area's aliases - the non-ML method, and the same idea as
    matcher._keyword_sims. Ties go to the area listed first, so it cannot win by luck."""
    patterns = {a: [re.compile(r"\b" + re.escape(w.lower()) + r"\b") for w in spec["areas"][a]["aliases"]]
                for a in areas}
    out = []
    for r in rows:
        text = r["text"].lower()
        hits = [sum(1 for p in patterns[a] if p.search(text)) for a in areas]
        out.append(areas[int(np.argmax(hits))])
    return out


# --------------------------------------------------------------------------- metrics
def metrics(y_true: Sequence[str], y_pred: Sequence[str], areas: List[str]) -> dict:
    from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

    acc = float(np.mean([t == p for t, p in zip(y_true, y_pred)]))
    macro_f1 = float(f1_score(y_true, y_pred, labels=areas, average="macro", zero_division=0))
    pr, rc, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=areas, zero_division=0)
    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "per_area": {a: {"precision": float(pr[i]), "recall": float(rc[i]), "f1": float(f1[i]),
                         "support": int(support[i])} for i, a in enumerate(areas)},
        "confusion": confusion_matrix(y_true, y_pred, labels=areas).tolist(),
    }


def bootstrap_by_domain(rows: List[dict], y_pred: Sequence[str], areas: List[str],
                        metric: str = "macro_f1", n_boot: int = 1000, seed: int = SEED) -> Tuple[float, float]:
    """95% interval, resampling WHOLE DOMAINS.

    Stories from one product share vocabulary, so rows are not independent and a row-level bootstrap would
    report an interval that is far too narrow. With only 4 held-out domains the interval is wide - that is
    the honest width, not a defect.
    """
    by_domain: Dict[str, List[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_domain[r["domain"]].append(i)
    domains = sorted(by_domain)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        picked = rng.choice(len(domains), size=len(domains), replace=True)
        idx = [i for d in picked for i in by_domain[domains[d]]]
        yt = [rows[i]["area"] for i in idx]
        yp = [y_pred[i] for i in idx]
        if len(set(yt)) < 2:
            continue
        values.append(metrics(yt, yp, areas)[metric])
    if not values:
        return float("nan"), float("nan")
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def paired_bootstrap(rows: List[dict], pred_a: Sequence[str], pred_b: Sequence[str], areas: List[str],
                     metric: str = "macro_f1", n_boot: int = 1000, seed: int = SEED) -> Tuple[float, float, float]:
    """mean(A - B) with a 95% interval, both scored on the SAME resampled domains.

    Asks "is A better than B on the products we have?", which two separate intervals cannot answer.
    Positive and an interval clear of zero = A is better.
    """
    by_domain: Dict[str, List[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_domain[r["domain"]].append(i)
    domains = sorted(by_domain)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        picked = rng.choice(len(domains), size=len(domains), replace=True)
        idx = [i for d in picked for i in by_domain[domains[d]]]
        yt = [rows[i]["area"] for i in idx]
        if len(set(yt)) < 2:
            continue
        a = metrics(yt, [pred_a[i] for i in idx], areas)[metric]
        b = metrics(yt, [pred_b[i] for i in idx], areas)[metric]
        diffs.append(a - b)
    if not diffs:
        return float("nan"), float("nan"), float("nan")
    return float(np.mean(diffs)), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


# --------------------------------------------------------------------------- training
def build_pairs(rows: List[dict], area_texts: Dict[str, List[str]], per_story: int = 0,
                seed: int = SEED) -> List[Tuple[str, str]]:
    """(story text, a skill text of its area). per_story=0 means all of them.

    Using all three multiplies the data by three at no cost and, more importantly, stops one string
    becoming "the" text of an area - which is what would make "springboot" stop working.
    """
    rng = random.Random(seed)
    pairs = []
    for r in rows:
        options = area_texts[r["area"]]
        chosen = options if per_story <= 0 else rng.sample(options, min(per_story, len(options)))
        pairs += [(r["text"], t) for t in chosen]
    rng.shuffle(pairs)
    return pairs


def encoder_for(model) -> Callable[[List[str]], np.ndarray]:
    return lambda texts: model.encode(texts, normalize_embeddings=True, show_progress_bar=False)


def load_model(name: str):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        raise SystemExit("sentence-transformers is not installed. It is already pinned in "
                         "requirements.txt:  pip install -r requirements.txt")
    return SentenceTransformer(name)


def train(base: str, pairs: List[Tuple[str, str]], val_rows: List[dict], area_texts: Dict[str, List[str]],
          areas: List[str], epochs: int, batch_size: int, agg: str, seed: int = SEED):
    """Fine-tune one epoch at a time, keeping the best epoch by validation macro-F1."""
    import torch
    from sentence_transformers import InputExample, losses
    from torch.utils.data import DataLoader

    torch.manual_seed(seed)
    model = load_model(base)
    examples = [InputExample(texts=[a, b]) for a, b in pairs]
    loader = DataLoader(examples, shuffle=True, batch_size=batch_size, drop_last=True)
    loss = losses.MultipleNegativesRankingLoss(model)

    val_texts = [r["text"] for r in val_rows]
    best, best_epoch, history = -1.0, 0, []
    best_state = None
    for epoch in range(1, epochs + 1):
        model.fit(train_objectives=[(loader, loss)], epochs=1,
                  warmup_steps=max(10, len(loader) // 10), show_progress_bar=True)
        pred = predict_from_scores(score_matrix(encoder_for(model), val_texts, area_texts, areas, agg), areas)
        m = metrics([r["area"] for r in val_rows], pred, areas)
        history.append({"epoch": epoch, "val_macro_f1": m["macro_f1"], "val_accuracy": m["accuracy"]})
        print(f"  epoch {epoch}: val macro-F1 {m['macro_f1']:.3f}  accuracy {m['accuracy']:.3f}")
        if m["macro_f1"] > best:
            best, best_epoch = m["macro_f1"], epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"  best epoch: {best_epoch} (val macro-F1 {best:.3f})")
    return model, {"best_epoch": best_epoch, "best_val_macro_f1": best, "history": history}


# --------------------------------------------------------------------------- reporting
def print_table(results: Dict[str, dict], areas: List[str]) -> None:
    print(f"\n{'predictor':<34}{'accuracy':>10}{'macro-F1':>10}{'95% CI (macro-F1)':>22}")
    for name, r in results.items():
        lo, hi = r["ci"]
        ci = f"[{lo:.3f}, {hi:.3f}]" if lo == lo else "n/a"
        print(f"{name:<34}{r['metrics']['accuracy']:>10.3f}{r['metrics']['macro_f1']:>10.3f}{ci:>22}")


def print_per_area(name: str, m: dict, areas: List[str]) -> None:
    print(f"\nper area - {name}")
    print(f"  {'area':<12}{'precision':>11}{'recall':>9}{'F1':>8}{'support':>9}")
    for a in areas:
        p = m["per_area"][a]
        print(f"  {a:<12}{p['precision']:>11.3f}{p['recall']:>9.3f}{p['f1']:>8.3f}{p['support']:>9}")
    print(f"\n  confusion (rows = true, columns = predicted): {', '.join(areas)}")
    for a, row in zip(areas, m["confusion"]):
        print(f"    {a:<12}" + "".join(f"{v:>7}" for v in row))


def save_predictions(path: str, rows: List[dict], preds: Dict[str, List[str]]) -> None:
    """Every test story with what each predictor said - the input for error analysis in the report."""
    names = list(preds)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["domain", "area", "title", "text"] + names)
        w.writeheader()
        for i, r in enumerate(rows):
            w.writerow({"domain": r["domain"], "area": r["area"], "title": r["title"], "text": r["text"],
                        **{n: preds[n][i] for n in names}})


# --------------------------------------------------------------------------- main
def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(prog="python -m agent2_ops.train_matcher")
    p.add_argument("--data-dir", default=DATA_DIR)
    p.add_argument("--base-model", default=BASE_MODEL)
    p.add_argument("--extra-models", nargs="*", default=[], help="more FROZEN models to compare (no training)")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--pairs-per-story", type=int, default=0, help="0 = every skill text of the area")
    p.add_argument("--agg", choices=["max", "mean"], default="max")
    p.add_argument("--skills", choices=["train", "probe", "both"], default="train",
                   help="which skill texts to SCORE against: the ones seen in training, unseen probes, "
                        "or both side by side. Training always uses the trained ones.")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--eval-model", default=None,
                   help="score a model already saved on disk (e.g. models/matcher_ft) instead of training")
    p.add_argument("--baselines-only", action="store_true",
                   help="no fine-tuning; the frozen models are still compared")
    p.add_argument("--skip-frozen", action="store_true",
                   help="also skip the frozen models: rules only, sentence-transformers not needed")
    p.add_argument("--save", action="store_true", help=f"save the fine-tuned model to {SAVE_DIR}")
    p.add_argument("--mlflow", action="store_true")
    p.add_argument("--predictions", default="reports/m4_test_predictions.csv")
    args = p.parse_args(argv)

    spec = load_areas()
    areas = sorted(spec["areas"])
    area_texts = skill_texts(spec)          # always what TRAINING pairs are built from
    if args.skills == "train":
        variants = [("", area_texts)]
    elif args.skills == "probe":
        variants = [("", probe_texts(spec))]
    else:
        variants = [(" [seen skills]", area_texts), (" [unseen skills]", probe_texts(spec))]
    train_rows, val_rows, test_rows = (load_split(s, args.data_dir) for s in ("train", "val", "test"))
    test_texts = [r["text"] for r in test_rows]
    y_true = [r["area"] for r in test_rows]
    print(f"train {len(train_rows)} | val {len(val_rows)} | test {len(test_rows)} "
          f"({len({r['domain'] for r in test_rows})} held-out domains) | areas {', '.join(areas)}")

    results: Dict[str, dict] = {}
    preds: Dict[str, List[str]] = {}

    def record(name: str, y_pred: List[str]) -> None:
        preds[name] = y_pred
        results[name] = {"metrics": metrics(y_true, y_pred, areas),
                         "ci": bootstrap_by_domain(test_rows, y_pred, areas, seed=args.seed)}

    record("random", baseline_random(test_rows, areas, args.seed))
    record("majority class", baseline_majority(test_rows, train_rows))
    record("keyword overlap", baseline_keywords(test_rows, spec, areas))

    frozen_names = [] if args.skip_frozen else [args.base_model] + list(args.extra_models)
    for name in frozen_names:
        model = load_model(name)
        for suffix, texts in variants:
            record(f"frozen {name.split('/')[-1]}{suffix}", predict_from_scores(
                score_matrix(encoder_for(model), test_texts, texts, areas, args.agg), areas))

    info = {}
    has_finetuned = False
    if args.eval_model:
        # No training: load what is on disk and score it. Used to regenerate the report, to log to
        # MLflow after the fact, or to re-check a model after changing areas.yaml.
        print(f"\nscoring the saved model at {args.eval_model} (no training)")
        model = load_model(args.eval_model)
        for suffix, texts in variants:
            record(f"FINE-TUNED {Path(args.eval_model).name}{suffix}", predict_from_scores(
                score_matrix(encoder_for(model), test_texts, texts, areas, args.agg), areas))
        has_finetuned = True
    elif not args.baselines_only and not args.skip_frozen:
        pairs = build_pairs(train_rows, area_texts, args.pairs_per_story, args.seed)
        print(f"\ntraining on {len(pairs)} pairs from {len(train_rows)} stories "
              f"({len(pairs) // max(len(train_rows), 1)} per story), {args.epochs} epochs")
        model, info = train(args.base_model, pairs, val_rows, area_texts, areas,
                            args.epochs, args.batch_size, args.agg, args.seed)
        for suffix, texts in variants:
            record(f"FINE-TUNED {args.base_model.split('/')[-1]}{suffix}", predict_from_scores(
                score_matrix(encoder_for(model), test_texts, texts, areas, args.agg), areas))
        has_finetuned = True
        if args.save:
            Path(SAVE_DIR).parent.mkdir(parents=True, exist_ok=True)
            model.save(SAVE_DIR)
            print(f"\nsaved to {SAVE_DIR}  ->  set SKILL_MODEL={SAVE_DIR} in .env to serve it")

    print_table(results, areas)
    headline = list(results)[-1]
    print_per_area(headline, results[headline]["metrics"], areas)

    def compare(a: str, b: str, label: str) -> None:
        mean, lo, hi = paired_bootstrap(test_rows, preds[a], preds[b], areas, seed=args.seed)
        verdict = ("clearly better" if lo > 0 else "clearly worse" if hi < 0 else
                   "not separable on this test set")
        print(f"  {label}: {mean:+.3f} [{lo:+.3f}, {hi:+.3f}] -> {verdict}")

    if has_finetuned:
        print("\npaired comparisons, macro-F1 (both sides scored on the SAME resampled domains):")
        for suffix, _ in variants:
            ft = next((k for k in results if k.startswith("FINE-TUNED") and k.endswith(suffix)), None)
            fz = next((k for k in results if k.startswith("frozen") and k.endswith(suffix)), None)
            if ft and fz:
                compare(ft, fz, f"fine-tuned minus frozen{suffix or ''}")
        if len(variants) == 2:
            seen = next((k for k in results if k.startswith("FINE-TUNED") and k.endswith(variants[0][0])), None)
            unseen = next((k for k in results if k.startswith("FINE-TUNED") and k.endswith(variants[1][0])), None)
            if seen and unseen:
                compare(seen, unseen, "COST OF THE OPEN VOCABULARY (seen minus unseen skill texts)")
                print("     An interval containing 0 means skill text the model has never seen works as well\n"
                      "     as the text it trained on - which is what matcher.py needs, since members write\n"
                      "     their own skills. A large positive gap means it memorised the training strings.")
        print("  (an interval containing 0 means this test set cannot tell the two apart, which is\n"
              "   a result worth reporting as it stands.)")

    Path(args.predictions).parent.mkdir(parents=True, exist_ok=True)
    save_predictions(args.predictions, test_rows, preds)
    print(f"\npredictions for error analysis: {args.predictions}")

    Path("reports").mkdir(exist_ok=True)
    Path("reports/m4_results.json").write_text(json.dumps(
        {"results": {k: v["metrics"] | {"ci_macro_f1": v["ci"]} for k, v in results.items()},
         "training": info, "areas": areas, "agg": args.agg, "seed": args.seed}, indent=2), encoding="utf-8")
    print("numbers for the report: reports/m4_results.json")

    if args.mlflow:
        # MLflow is a nice-to-have. A server that is not running must never cost a training run:
        # everything above is already on disk by this point, and this block only reports.
        try:
            _log_mlflow(results, areas, info, spec, args, len(train_rows), len(test_rows))
        except Exception as e:
            print(f"\nMLflow not reachable ({type(e).__name__}): {str(e)[:120]}")
            print("  Nothing was lost - the table above and reports/ are written.")
            print("  Start it with:  docker compose up -d")
            print("  Or log to a local folder instead, no Docker needed:")
            print("    MLFLOW_TRACKING_URI=file:./mlruns python -m agent2_ops.train_matcher --eval-model "
                  f"{SAVE_DIR} --mlflow")


def _log_mlflow(results, areas, info, spec, args, n_train, n_test) -> None:
    import mlflow

    if True:
        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
        mlflow.set_experiment(EXPERIMENT)
        for name, r in results.items():
            with mlflow.start_run(run_name=name):
                mlflow.log_params({"predictor": name, "agg": args.agg, "seed": args.seed,
                                   "skills": args.skills,
                                   "n_train": n_train, "n_test": n_test,
                                   "label_set_id": spec.get("label_set_id", "")})
                if name.startswith("FINE-TUNED"):
                    mlflow.log_params({"base_model": args.base_model, "epochs": args.epochs,
                                       "batch_size": args.batch_size,
                                       "pairs_per_story": args.pairs_per_story or 3,
                                       "best_epoch": info.get("best_epoch")})
                    for h in info.get("history", []):
                        mlflow.log_metric("val_macro_f1", h["val_macro_f1"], step=h["epoch"])
                lo, hi = r["ci"]
                mlflow.log_metrics({"test_accuracy": r["metrics"]["accuracy"],
                                    "test_macro_f1": r["metrics"]["macro_f1"],
                                    "test_macro_f1_lo": lo, "test_macro_f1_hi": hi,
                                    **{f"f1_{a}": r["metrics"]["per_area"][a]["f1"] for a in areas}})
        print(f"logged {len(results)} runs to MLflow experiment '{EXPERIMENT}'")


if __name__ == "__main__":
    main(sys.argv[1:])
