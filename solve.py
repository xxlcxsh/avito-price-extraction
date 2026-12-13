import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

from models import fit_bert, fit_classic
from prices import NONE, VERTICALS, candidates, clean_train, load_chats


MODEL = "cointegrated/rubert-tiny2"
REVISIONS = {
    MODEL: "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae",
    "ai-forever/ruBert-base": "5d5ff77c00c76b9304231b49567d102c8151f53e",
    "DeepPavlov/rubert-base-cased-sentence": "78b5122d6365337dd4114281b0d08cd1edbb3bc8",
}
SEED = 2026


def flatten(chats, rows):
    examples = [candidate for row in rows for candidate in row]
    labels = [candidate.text == chat.target for chat, row in zip(chats, rows) for candidate in row]
    return examples, np.asarray(labels, dtype=np.int64)


def candidate_groups(rows, chats=None):
    offset = 0
    result = []
    for i, row in enumerate(rows):
        if row and (chats is None or chats[i].target == NONE or any(
            c.text == chats[i].target for c in row
        )):
            result.append(list(range(offset, offset + len(row))))
        offset += len(row)
    return result


def best_candidates(rows, scores):
    choices = []
    certainty = []
    start = 0
    for row in rows:
        if row:
            local = int(scores[start:start + len(row)].argmax())
            choices.append(row[local].text)
            certainty.append(scores[start + local])
        else:
            choices.append(NONE)
            certainty.append(-1.0)
        start += len(row)
    if start != len(scores):
        raise ValueError("Candidate and score counts disagree")
    return np.asarray(choices), np.asarray(certainty)


def predict(chats, choices, scores, thresholds):
    cutoffs = np.fromiter((thresholds[c.vertical] for c in chats), dtype=float)
    return np.where(scores >= cutoffs, choices, NONE)


def evaluate(chats, predictions):
    targets = np.asarray([c.target for c in chats])
    groups = np.asarray([c.vertical for c in chats])
    result = {}
    for vertical in VERTICALS:
        mask = groups == vertical
        gold, pred = targets[mask], predictions[mask]
        p = np.count_nonzero(pred != NONE)
        t = np.count_nonzero(gold != NONE)
        c = np.count_nonzero((pred != NONE) & (pred == gold))
        result[vertical] = 2 * c / (p + t) if p + t else 0
    return sum(result.values()) / len(result), result


def threshold_curve(targets, choices, scores, grid):
    accepted = scores[:, None] >= grid[None, :]
    p = (accepted & (choices != NONE)[:, None]).sum(axis=0)
    c = (accepted & ((choices == targets) & (targets != NONE))[:, None]).sum(axis=0)
    t = np.count_nonzero(targets != NONE)
    return np.divide(2 * c, p + t, out=np.zeros_like(grid), where=p + t != 0)


def calibrate(chats, choices, scores):
    targets = np.asarray([c.target for c in chats])
    groups = np.asarray([c.vertical for c in chats])
    grid = np.linspace(0.05, 0.75, 141)
    curves = {}
    for vertical in VERTICALS:
        mask = groups == vertical
        curves[vertical] = threshold_curve(targets[mask], choices[mask], scores[mask], grid)
    overall = np.mean(list(curves.values()), axis=0)
    common = float(grid[int(overall.argmax())])
    # Keep vertical-specific thresholds close to the global estimate.
    return {
        vertical: float(grid[np.argmax(curve - 0.4 * (grid - common) ** 2)])
        for vertical, curve in curves.items()
    }


def coverage(chats, rows):
    total = sum(chat.target != NONE for chat in chats)
    covered = sum(
        chat.target != NONE and any(c.text == chat.target for c in row)
        for chat, row in zip(chats, rows)
    )
    return f"{covered}/{total}"


def out_of_fold(chats, rows, models, args, extra_data, extra_groups):
    splitter = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=SEED)
    strata = [f"{c.vertical}/{c.target != NONE}" for c in chats]
    offsets = np.cumsum([0] + [len(row) for row in rows])
    results = {model: np.empty(offsets[-1], dtype=np.float64) for model in models}
    rank_ensemble = [np.zeros(len(data), dtype=np.float64) for data in extra_data]
    for fold, (train, holdout) in enumerate(splitter.split(chats, strata), 1):
        print(f"Fold {fold}/{splitter.n_splits}", flush=True)
        fit_chats, fit_rows = [chats[i] for i in train], [rows[i] for i in train]
        examples, labels = flatten(fit_chats, fit_rows)
        held_rows = [rows[i] for i in holdout]
        held_chats = [chats[i] for i in holdout]
        held, _ = flatten(held_chats, held_rows)
        for name in models:
            use_extra = name == "rank"
            outputs = fit_model(
                name, examples, labels, [held] + (extra_data if use_extra else []), args,
                SEED + fold, candidate_groups(fit_rows, fit_chats),
                [candidate_groups(held_rows)] + (extra_groups if use_extra else []),
            )
            scores = outputs[0]
            if use_extra:
                for average, predictions in zip(rank_ensemble, outputs[1:], strict=True):
                    average += predictions / splitter.n_splits
            cursor = 0
            for i, row in zip(holdout, held_rows):
                results[name][offsets[i]:offsets[i + 1]] = scores[cursor:cursor + len(row)]
                cursor += len(row)
    return results, rank_ensemble


def fit_model(name, examples, labels, splits, args, seed, train_groups, split_groups):
    if name == "classic":
        return fit_classic(examples, labels, splits, seed)
    revision = REVISIONS.get(args.checkpoint)
    return fit_bert(
        examples, labels, splits, seed, args.checkpoint, revision, args.epochs, args.batch_size,
        train_groups=train_groups if name == "rank" else None,
        split_groups=split_groups if name == "rank" else None,
        freeze_layers=args.freeze_layers, max_length=args.max_length,
    )


def blends(scores):
    variations = dict(scores)
    if "classic" in scores and "bert" in scores:
        variations["blend"] = 0.70 * scores["bert"] + 0.30 * scores["classic"]
    if "classic" in scores and "rank" in scores:
        variations["rank-blend"] = 0.80 * scores["rank"] + 0.20 * scores["classic"]
    if "classic" in scores and "rank-ensemble" in scores:
        variations["rank-ensemble-blend"] = (
            0.80 * scores["rank-ensemble"] + 0.20 * scores["classic"]
        )
    return variations


def report(label, chats, output):
    score, per_vertical = evaluate(chats, output)
    details = " ".join(f"{key}={value:.4f}" for key, value in per_vertical.items())
    print(f"{label} macro-F1={score:.4f} {details}", flush=True)
    return score


def write_answer(path, chats, predictions):
    ids = [chat.id for chat in chats]
    if len(set(ids)) != len(ids) or any(not item for item in ids):
        raise ValueError("Test IDs must be unique and nonempty")
    for chat, output in zip(chats, predictions, strict=True):
        if output != NONE and (not output or output != output.strip() or not any(
            not seller and output in message for seller, message in chat.messages
        )):
            raise ValueError(f"Invalid prediction for {chat.id}")
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("chat_id", "target_price"))
        writer.writerows(zip(ids, predictions, strict=True))
    with tmp.open(encoding="utf-8", newline="") as stream:
        read = list(csv.reader(stream))
    if read[0] != ["chat_id", "target_price"] or read[1:] != [
        [id_, target] for id_, target in zip(ids, predictions, strict=True)
    ]:
        raise ValueError("CSV round-trip verification failed")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description="Extract the buyer's highest offered price")
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    parser.add_argument("--models", choices=("all", "classic", "bert", "rank"), default="all")
    parser.add_argument("--rank-only", action="store_true", help="Skip the classic branch in rank mode")
    parser.add_argument("--save-scores", type=Path, help="Save candidate scores for local model comparisons")
    parser.add_argument("--checkpoint", default=MODEL)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--freeze-layers", type=int, default=0)
    parser.add_argument("--max-length", type=int, default=112)
    parser.add_argument("--folds", type=int, default=3)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.max_length < 16:
        parser.error("Use positive epochs and batch size and a token limit of at least 16")
    if args.folds < 2 or args.freeze_layers < 0:
        parser.error("Use at least two folds and a nonnegative layer freeze count")

    val = load_chats(args.data_dir / "val.csv")
    train = clean_train(load_chats(args.data_dir / "train.csv"), val)
    test = load_chats(args.data_dir / "test.csv")
    train_rows, val_rows, test_rows = ([candidates(c) for c in split] for split in (train, val, test))
    print(f"Candidate coverage train={coverage(train, train_rows)} val={coverage(val, val_rows)}", flush=True)
    if args.rank_only and args.models != "rank":
        parser.error("--rank-only requires --models rank")
    names = {
        "all": ("classic", "bert"),
        "rank": ("rank",) if args.rank_only else ("classic", "rank"),
    }.get(args.models, (args.models,))
    val_examples, _ = flatten(val, val_rows)
    test_examples, _ = flatten(test, test_rows)
    extra_data = [val_examples, test_examples]
    extra_groups = [candidate_groups(val_rows), candidate_groups(test_rows)]
    fold_scores, rank_ensemble = out_of_fold(
        train, train_rows, names, args, extra_data, extra_groups
    )
    oof = blends(fold_scores)
    thresholds = {}
    for name, scores in oof.items():
        choices, confidence = best_candidates(train_rows, scores)
        thresholds[name] = calibrate(train, choices, confidence)
        report(f"OOF {name}", train, predict(train, choices, confidence, thresholds[name]))
        print(f"  thresholds {thresholds[name]}", flush=True)

    examples, labels = flatten(train, train_rows)
    val_scores, test_scores = {}, {}
    for name in names:
        print(f"Training final {name}", flush=True)
        val_scores[name], test_scores[name] = fit_model(
            name, examples, labels, extra_data, args, SEED,
            candidate_groups(train_rows, train), extra_groups,
        )
    if "rank" in names:
        # Compare the refit to an average that also uses the three fold models.
        val_scores["rank-ensemble"] = 0.60 * val_scores["rank"] + 0.40 * rank_ensemble[0]
        test_scores["rank-ensemble"] = 0.60 * test_scores["rank"] + 0.40 * rank_ensemble[1]
        thresholds["rank-ensemble"] = thresholds["rank"]
        if "classic" in names:
            thresholds["rank-ensemble-blend"] = thresholds["rank-blend"]
    if args.save_scores:
        from ensemble import save_scores

        save_scores(args.save_scores, (train, val, test), (train_rows, val_rows, test_rows),
                    (oof, blends(val_scores), blends(test_scores)))
    quality = {}
    for name, scores in blends(val_scores).items():
        choices, confidence = best_candidates(val_rows, scores)
        predictions = predict(val, choices, confidence, thresholds[name])
        quality[name] = report(f"Val {name}", val, predictions)

    selected = max(quality, key=quality.get)
    choices, confidence = best_candidates(test_rows, blends(test_scores)[selected])
    predictions = predict(test, choices, confidence, thresholds[selected])
    write_answer(args.output, test, predictions)
    print(f"Selected {selected}; wrote {len(test)} rows to {args.output}", flush=True)


if __name__ == "__main__":
    main()
