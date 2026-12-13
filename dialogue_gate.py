import argparse
import re
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from ensemble import candidate_slices, paired_interval, save_scores
from prices import NONE, VERTICALS
from review import load_inputs, shortlist, transcript
from solve import SEED, best_candidates, calibrate, evaluate, predict, report, write_answer


def features(chats, rows, models, scores, thresholds):
    dialogs = []
    excerpts = []
    numeric = []
    for chat, row, subset in zip(chats, rows, candidate_slices(rows), strict=True):
        rank = scores[subset]
        selected = shortlist(row, rank)
        surfaces = [row[i].text for i in selected]
        context = transcript(chat, surfaces, max_chars=1800)
        dialogs.append(re.sub(r"\d+", "0", chat.vertical + " " + context))
        if not selected:
            excerpts.append("")
            numeric.append([0] * 15 + [chat.vertical == v for v in VERTICALS])
            continue
        top = selected[0]
        excerpts.append(re.sub(r"\d+", "0", row[top].context))
        other = rank[selected[1]] if len(selected) > 1 else 0
        candidate = row[top]
        num = [
            rank[top], other, rank[top] - other, thresholds[chat.vertical], *models[subset][top],
            len(selected), np.log1p(len(row)), len(chat.messages), *candidate.features[2:7],
            *[chat.vertical == v for v in VERTICALS],
        ]
        numeric.append(num)
    return dialogs, excerpts, np.asarray(numeric, dtype=np.float64)


def design(train, hold):
    lines, phrases, dense = train
    vec_dialog = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True)
    vec_words = TfidfVectorizer(ngram_range=(1, 3), min_df=3, sublinear_tf=True)
    vec_chars = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=80_000,
                               min_df=4, sublinear_tf=True)
    scale = StandardScaler()
    matrix = hstack([vec_dialog.fit_transform(lines), vec_words.fit_transform(phrases),
                     vec_chars.fit_transform(phrases), csr_matrix(scale.fit_transform(dense))],
                    format="csr")
    outputs = [matrix]
    for lines, phrases, dense in hold:
        outputs.append(hstack([vec_dialog.transform(lines), vec_words.transform(phrases),
                               vec_chars.transform(phrases), csr_matrix(scale.transform(dense))],
                              format="csr"))
    return outputs


def select(data, indices):
    lines, excerpts, numeric = data
    return [lines[i] for i in indices], [excerpts[i] for i in indices], numeric[indices]


def fit_gates(x_fit, hold, design_data, labels):
    encoded = design(select(design_data, x_fit), hold)
    results = [[], []]
    for j, y in enumerate(labels):
        clf = LogisticRegression(C=2.0, solver="liblinear", max_iter=160, random_state=SEED)
        clf.fit(encoded[0], y[x_fit])
        results[j] = [clf.predict_proba(x)[:, 1] for x in encoded[1:]]
    return results


def main():
    parser = argparse.ArgumentParser(description="Learn a text-only signal for price presence")
    parser.add_argument("--output", type=Path, default=Path(".av-cache/gate-answer.csv"))
    args = parser.parse_args()
    cache = Path(".av-cache")
    chats, rows, models, baseline, thresholds = load_inputs(
        Path("."), cache / "reference-scores.npz", cache / "challenger-scores.npz"
    )
    computed = tuple(features(c, r, x, s, thresholds)
                     for c, r, x, s in zip(chats, rows, models, baseline, strict=True))
    top = tuple(best_candidates(r, s) for r, s in zip(rows, baseline, strict=True))
    targets = np.asarray([c.target for c in chats[0]])
    labels = (targets != NONE, (targets != NONE) & (targets == top[0][0]))
    strata = [f"{c.vertical}/{c.target != NONE}" for c in chats[0]]
    scores = [np.empty(len(targets)), np.empty(len(targets))]

    splitter = StratifiedKFold(3, shuffle=True, random_state=SEED + 82)
    for fold, (train, held) in enumerate(splitter.split(chats[0], strata), 1):
        print(f"Text gate fold {fold}/3", flush=True)
        estimates = fit_gates(train, [select(computed[0], held)], computed[0], labels)
        for gate, estimate in zip(scores, estimates, strict=True):
            gate[held] = estimate[0]
    estimate = fit_gates(np.arange(len(targets)), computed[1:], computed[0], labels)
    both = [(oof, *rest) for oof, rest in zip(scores, estimate, strict=True)]
    save_scores(cache / "text-gate.npz", chats, rows, tuple(
        {"mentions": a, "correct-top1": b} for a, b in zip(*both, strict=True)
    ))
    reference = tuple(predict(c, *p, thresholds) for c, p in zip(chats, top, strict=True))
    variants = {"reference": reference}
    for j, name in enumerate(("price-exists", "correct-top1")):
        for weight in (0.20, 0.40, 0.65, 1.0):
            smoothed = tuple(a * (1 - weight) + b * weight for (_, a), b in zip(top, both[j]))
            cutoffs = calibrate(chats[0], top[0][0], smoothed[0])
            outcome = tuple(predict(c, p[0], s, cutoffs) for c, p, s in zip(chats, top, smoothed))
            key = f"{name} {weight}"
            report(f"OOF {key}", chats[0], outcome[0])
            report(f"Val {key}", chats[1], outcome[1])
            variants[key] = outcome
    winner = max(variants, key=lambda key: evaluate(chats[1], variants[key][1])[0])
    if winner != "reference":
        outcome = variants[winner]
        print("Difference interval", paired_interval(chats[1], reference[1], outcome[1]), flush=True)
        write_answer(args.output, chats[2], outcome[2])
    print("Selected", winner, flush=True)


if __name__ == "__main__":
    main()
