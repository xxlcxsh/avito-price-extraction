import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from prices import NONE, VERTICALS, candidates, clean_train, load_chats
from solve import (
    SEED, best_candidates, calibrate, predict, report, threshold_curve, write_answer,
)


SPLITS = ("train", "val", "test")


def fingerprint(chats, rows):
    digest = hashlib.sha256()
    for chat, row in zip(chats, rows, strict=True):
        digest.update(json.dumps(
            (chat.id, chat.vertical, chat.target, [c.context for c in row]),
            ensure_ascii=False, separators=(",", ":"),
        ).encode("utf-8"))
    return digest.hexdigest()


def save_scores(path, chats, rows, scores):
    arrays = {}
    for split, labels, candidates_, variants in zip(SPLITS, chats, rows, scores, strict=True):
        arrays[f"{split}:fingerprint"] = np.asarray(fingerprint(labels, candidates_))
        arrays.update({f"{split}:{name}": values for name, values in variants.items()})
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def read_scores(path, chats, rows):
    result = []
    with np.load(path, allow_pickle=False) as archive:
        for split, labels, candidates_ in zip(SPLITS, chats, rows, strict=True):
            marker = f"{split}:fingerprint"
            if archive[marker].item() != fingerprint(labels, candidates_):
                raise ValueError(f"{path}: candidate data does not match {split}")
            result.append({
                key.split(":", 1)[1]: archive[key] for key in archive.files
                if key.startswith(f"{split}:") and key != marker
            })
    return result


def candidate_slices(rows):
    offsets = np.cumsum([0] + [len(row) for row in rows])
    return [slice(left, right) for left, right in zip(offsets[:-1], offsets[1:])]


def mixture_search(chats, rows, matrix):
    # Tune jointly on OOF candidates. Shrink vertical weights toward the
    # shared solution so small improvements don't select extreme mixtures.
    grid = np.linspace(0.10, 0.75, 131)
    weights = [
        np.array((x, y, 10 - x - y), dtype=float) / 10
        for x in range(0, 9) for y in range(0, 11 - x)
    ]
    targets = np.asarray([c.target for c in chats])
    groups = np.asarray([VERTICALS.index(c.vertical) for c in chats])
    masks = [groups == i for i in range(len(VERTICALS))]
    objective = []
    for weight in weights:
        choices, scores = best_candidates(rows, matrix @ weight)
        objective.append(np.array([
            threshold_curve(targets[mask], choices[mask], scores[mask], grid)
            for mask in masks
        ]))
    objective = np.asarray(objective)
    shared = weights[int(objective.max(axis=2).mean(axis=1).argmax())]
    distance = np.sum((np.stack(weights) - shared) ** 2, axis=1)
    selected = {}
    for i, vertical in enumerate(VERTICALS):
        best = int((objective[:, i].max(axis=1) - 0.018 * distance).argmax())
        selected[vertical] = weights[best]
    return shared, selected


def combine(chats, rows, matrix, weights):
    dense = np.repeat([weights[c.vertical] for c in chats], [len(row) for row in rows], axis=0)
    return (matrix * dense).sum(axis=1)


def stack_features(chats, rows, matrix):
    dense = []
    for chat, row, subset in zip(chats, rows, candidate_slices(rows), strict=True):
        if not row:
            continue
        scores = matrix[subset]
        clipped = np.clip(scores, 1e-4, 1 - 1e-4)
        logits = np.log(clipped) - np.log1p(-clipped)
        maxima = logits.max(axis=0)
        largest = scores.max(axis=0)
        for i, c in enumerate(row):
            dense.append([
                VERTICALS.index(chat.vertical), *logits[i], *maxima, *(logits[i] - maxima),
                *largest, *scores[i], np.log1p(len(row)),
                c.features[0], c.features[2], c.features[3],
                c.features[6], c.features[7], c.features[12],
            ])
    return np.asarray(dense, dtype=np.float64)


def fit_stack(chats, rows, train_features, val_features, test_features):
    labels = np.asarray([c.text == chat.target for chat, row in zip(chats, rows) for c in row])
    strata = [f"{c.vertical}/{c.target != NONE}" for c in chats]
    slices = candidate_slices(rows)
    indices = np.arange(len(labels))
    oof = np.empty(len(labels))

    def model():
        return make_pipeline(
            ColumnTransformer([
                ("vertical", OneHotEncoder(), [0]),
                ("numeric", StandardScaler(), list(range(1, train_features.shape[1]))),
            ]),
            LogisticRegression(C=0.25, solver="liblinear", max_iter=160),
        )

    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + 27)
    for fit, hold in folds.split(chats, strata):
        fit_idx = np.concatenate([indices[slices[i]] for i in fit])
        hold_idx = np.concatenate([indices[slices[i]] for i in hold])
        predictor = model().fit(train_features[fit_idx], labels[fit_idx])
        oof[hold_idx] = predictor.predict_proba(train_features[hold_idx])[:, 1]
    predictor = model().fit(train_features, labels)
    return oof, predictor.predict_proba(val_features)[:, 1], predictor.predict_proba(test_features)[:, 1]


def stack_scores(chats, rows, matrices):
    features = [stack_features(c, r, x) for c, r, x in zip(chats, rows, matrices, strict=True)]
    return fit_stack(chats[0], rows[0], *features)


def paired_interval(chats, reference, challenger):
    rng = np.random.default_rng(SEED)
    differences = np.zeros(1500)
    for vertical in VERTICALS:
        indices = [i for i, chat in enumerate(chats) if chat.vertical == vertical]
        gold = np.array([chats[i].target for i in indices])
        samples = rng.integers(0, len(indices), size=(len(differences), len(indices)))
        truth = (gold != NONE)[samples].sum(axis=1)
        for prediction, direction in ((reference, -1), (challenger, 1)):
            predicted = prediction[indices]
            positives = (predicted != NONE)[samples].sum(axis=1)
            matches = ((predicted == gold) & (predicted != NONE))[samples].sum(axis=1)
            ratio = np.divide(2 * matches, positives + truth, out=np.zeros_like(differences),
                              where=positives + truth != 0)
            differences += direction * ratio / len(VERTICALS)
    return np.quantile(differences, (0.025, 0.975))


def main():
    parser = argparse.ArgumentParser(description="Compare and combine trained rankers")
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--challenger", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("answer-v2.csv"))
    args = parser.parse_args()
    val = load_chats(args.data_dir / "val.csv")
    chats = (clean_train(load_chats(args.data_dir / "train.csv"), val),
             val, load_chats(args.data_dir / "test.csv"))
    rows = tuple([candidates(chat) for chat in dataset] for dataset in chats)
    first = read_scores(args.reference, chats, rows)
    second = read_scores(args.challenger, chats, rows)
    matrices = []
    for i, (a, b) in enumerate(zip(first, second, strict=True)):
        rank = "rank-ensemble" if i else "rank"
        matrices.append(np.column_stack((a["classic"], a[rank], b[rank])))
    shared, vertical = mixture_search(chats[0], rows[0], matrices[0])
    print("Shared weights", shared, flush=True)
    print("Vertical weights", vertical, flush=True)
    variants = {
        "reference": (first[0]["rank-blend"], first[1]["rank-ensemble-blend"],
                      first[2]["rank-ensemble-blend"]),
        "challenger": tuple(x[:, 2] for x in matrices),
        "shared-mixture": tuple(x @ shared for x in matrices),
        "vertical-mixture": tuple(combine(c, r, x, vertical) for c, r, x in zip(chats, rows, matrices)),
        "equal-rankers": tuple(x @ np.array((0.20, 0.40, 0.40)) for x in matrices),
        "stack": stack_scores(chats, rows, matrices),
    }
    if args.reference.resolve() != args.challenger.resolve():
        variants["reference-stack"] = stack_scores(chats, rows, [x[:, (0, 1, 1)] for x in matrices])
        final_matrices = [
            np.column_stack((x[:, 0], x[:, 1], b["rank"]))
            for x, b in zip(matrices, second, strict=True)
        ]
        variants["challenger-final"] = tuple(x[:, 2] for x in final_matrices)
        variants["stack-with-challenger-final"] = stack_scores(chats, rows, final_matrices)

    quality = {}
    thresholds = {}
    predictions = {}
    for name, (fit_score, val_score, _) in variants.items():
        thresholds[name] = calibrate(chats[0], *best_candidates(rows[0], fit_score))
        val_prediction = predict(chats[1], *best_candidates(rows[1], val_score), thresholds[name])
        predictions[name] = val_prediction
        quality[name] = report(f"Val {name}", chats[1], val_prediction)
    selected = max(quality, key=quality.get)
    if selected == "reference":
        print("Reference wins; existing submission retained", flush=True)
        return
    low, high = paired_interval(chats[1], predictions["reference"], predictions[selected])
    print(f"Paired bootstrap interval for macro-F1 difference: [{low:+.4f}, {high:+.4f}]", flush=True)
    test_prediction = predict(
        chats[2], *best_candidates(rows[2], variants[selected][2]), thresholds[selected]
    )
    write_answer(args.output, chats[2], test_prediction)
    print(f"Selected {selected}; wrote {len(chats[2])} rows to {args.output}", flush=True)


if __name__ == "__main__":
    main()
