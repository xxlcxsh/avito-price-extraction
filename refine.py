import argparse
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ensemble import (
    candidate_slices, paired_interval, read_scores, stack_features, stack_scores,
)
from prices import NONE, VERTICALS, candidates, clean_train, load_chats
from solve import SEED, best_candidates, calibrate, evaluate, predict, report, write_answer


def group_features(chats, rows, models):
    base = stack_features(chats, rows, models)
    detail = []
    for chat, row, subset in zip(chats, rows, candidate_slices(rows), strict=True):
        if not row:
            continue
        scores = models[subset]
        surfaces = np.asarray([c.text for c in row])
        winner = surfaces[scores.argmax(axis=0)]
        for i, candidate in enumerate(row):
            different = surfaces != candidate.text
            runner_up = np.where(different[:, None], scores, 0).max(axis=0)
            detail.append([
                *candidate.features,
                *runner_up,
                *(scores[i] - runner_up),
                *(winner == candidate.text),
                np.count_nonzero(~different),
                len(set(surfaces)),
            ])
    return np.column_stack((base, np.asarray(detail, dtype=float)))


def cross_fit(chats, rows, features, labels, config):
    strata = [f"{c.vertical}/{c.target != NONE}" for c in chats]
    ids = np.repeat(np.arange(len(rows)), [len(r) for r in rows])
    oof = np.empty(len(labels))

    def fit(indices):
        estimator = CatBoostClassifier(
            **config, random_seed=SEED, thread_count=5,
            verbose=False, allow_writing_files=False,
        )
        return estimator.fit(features[0][indices], labels[indices])

    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + 27)
    for train, held in folds.split(chats, strata):
        mask = np.isin(ids, held)
        fitted = fit(np.isin(ids, train))
        oof[mask] = fitted.predict_proba(features[0][mask])[:, 1]
    fitted = fit(slice(None))
    return (oof, *(fitted.predict_proba(x)[:, 1] for x in features[1:]))


def calibrated(splits, rows, scores, thresholds=None):
    choices = tuple(best_candidates(r, p) for r, p in zip(rows, scores, strict=True))
    if thresholds is None:
        thresholds = calibrate(splits[0], *choices[0])
    return tuple(predict(c, *p, thresholds) for c, p in zip(splits, choices, strict=True))


def smooth_thresholds(chats, choices, scores):
    from solve import threshold_curve

    target = np.asarray([c.target for c in chats])
    grid = np.linspace(0.10, 0.75, 131)
    groups = np.asarray([c.vertical for c in chats])
    curves = []
    for vertical in VERTICALS:
        mask = groups == vertical
        curve = threshold_curve(target[mask], choices[mask], scores[mask], grid)
        smoothed = np.convolve(np.pad(curve, 4, mode="edge"), [1, 2, 3, 4, 5, 4, 3, 2, 1], "valid")
        curves.append(smoothed / 25)
    common = grid[np.mean(curves, axis=0).argmax()]
    return {
        vertical: float(grid[np.argmax(curve - 0.25 * (grid - common) ** 2)])
        for vertical, curve in zip(VERTICALS, curves, strict=True)
    }


def decision_features(chats, rows, columns, scores):
    features = []
    for chat, row, subset in zip(chats, rows, candidate_slices(rows), strict=True):
        vertical = [chat.vertical == v for v in VERTICALS]
        if not row:
            features.append([*vertical, *([0] * (6 + 2 * columns.shape[1]))])
            continue
        values = scores[subset]
        i = int(values.argmax())
        text = row[i].text
        different = np.asarray([c.text != text for c in row])
        runner_up = values[different].max(initial=0)
        raw = columns[subset]
        competing = np.where(different[:, None], raw, 0).max(axis=0)
        features.append([
            *vertical, values[i], runner_up, values[i] - runner_up, np.log1p(len(row)),
            row[i].features[6], row[i].features[7],
            *raw[i], *(raw[i] - competing),
        ])
    return np.asarray(features, dtype=float)


def verify_winners(chats, rows, matrix, scores):
    features = [
        decision_features(c, r, x, p) for c, r, x, p in zip(chats, rows, matrix, scores, strict=True)
    ]
    choices = tuple(best_candidates(r, p)[0] for r, p in zip(rows, scores, strict=True))
    labels = np.asarray([(text != NONE and text == c.target) for c, text in zip(chats[0], choices[0])])
    strata = [f"{c.vertical}/{c.target != NONE}" for c in chats[0]]
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + 51)
    oof = np.empty(len(labels))

    def fit(indices):
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.15, max_iter=160)).fit(
            features[0][indices], labels[indices]
        )

    for train, held in folds.split(chats[0], strata):
        oof[held] = fit(train).predict_proba(features[0][held])[:, 1]
    fitted = fit(slice(None))
    quality = (oof, *(fitted.predict_proba(x)[:, 1] for x in features[1:]))
    thresholds = calibrate(chats[0], choices[0], quality[0])
    return tuple(predict(c, x, p, thresholds) for c, x, p in zip(chats, choices, quality))


def main():
    parser = argparse.ArgumentParser(description="Compare second-level models against v2")
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--challenger", type=Path, required=True)
    parser.add_argument("--sentence", type=Path)
    parser.add_argument("--output", type=Path, default=Path("answer-v3.csv"))
    args = parser.parse_args()
    val = load_chats(args.data_dir / "val.csv")
    chats = (clean_train(load_chats(args.data_dir / "train.csv"), val),
             val, load_chats(args.data_dir / "test.csv"))
    rows = tuple([candidates(chat) for chat in dataset] for dataset in chats)
    first = read_scores(args.reference, chats, rows)
    second = read_scores(args.challenger, chats, rows)
    matrix = tuple(np.column_stack((a["classic"], a["rank" if i == 0 else "rank-ensemble"],
                                    b["rank"]))
                   for i, (a, b) in enumerate(zip(first, second, strict=True)))
    reference = stack_scores(chats, rows, matrix)
    predictions = {"v2": calibrated(chats, rows, reference)}
    report("Val v2", val, predictions["v2"][1])

    features = tuple(group_features(c, r, m) for c, r, m in zip(chats, rows, matrix, strict=True))
    labels = np.asarray([
        candidate.text == chat.target
        for chat, row in zip(chats[0], rows[0], strict=True) for candidate in row
    ])
    boosted = cross_fit(chats[0], rows[0], features, labels,
                        {"depth": 5, "iterations": 450, "learning_rate": 0.035})
    average = tuple(0.65 * a + 0.35 * b for a, b in zip(reference, boosted, strict=True))
    for name, result in (("boosting", boosted), ("blend", average), ("smoothed-v2", reference),
                         ("smoothed-blend", average)):
        thresholds = smooth_thresholds(chats[0], *best_candidates(rows[0], result[0])) if (
            name.startswith("smoothed")
        ) else None
        predictions[name] = calibrated(chats, rows, result, thresholds)
        report(f"Val {name}", val, predictions[name][1])
    predictions["dialog-verifier"] = verify_winners(chats, rows, matrix, reference)
    report("Val dialog-verifier", val, predictions["dialog-verifier"][1])
    if args.sentence:
        extra = read_scores(args.sentence, chats, rows)
        extended = tuple(np.column_stack((x, e["bert"])) for x, e in zip(matrix, extra, strict=True))
        stack = stack_scores(chats, rows, extended)
        stack_blend = tuple(0.35 * a + 0.65 * b for a, b in zip(reference, stack, strict=True))
        predictions["sentence-stack"] = calibrated(chats, rows, stack)
        predictions["sentence-blend"] = calibrated(chats, rows, stack_blend)
        predictions["sentence-verifier"] = verify_winners(chats, rows, extended, stack)
        for name in ("sentence-stack", "sentence-blend", "sentence-verifier"):
            report(f"Val {name}", val, predictions[name][1])
    selected = max(predictions, key=lambda key: evaluate(val, predictions[key][1])[0])
    if selected == "v2":
        print("v2 remains the best result", flush=True)
        return
    low, high = paired_interval(val, predictions["v2"][1], predictions[selected][1])
    print(f"Paired bootstrap interval [{low:+.4f}, {high:+.4f}]", flush=True)
    write_answer(args.output, chats[2], predictions[selected][2])
    print(f"Selected {selected}; wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
