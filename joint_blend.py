import argparse
from pathlib import Path

import numpy as np

from ensemble import candidate_slices, paired_interval, read_scores, stack_scores
from prices import VERTICALS
from review import load_inputs, shortlist
from solve import best_candidates, calibrate, evaluate, predict, report, write_answer


def align(rows, scores, joint):
    aligned = np.zeros(len(scores), dtype=float)
    for row, subset, p in zip(rows, candidate_slices(rows), joint, strict=True):
        table = {row[j].text: p[i] for i, j in enumerate(shortlist(row, scores[subset]), 1)}
        aligned[subset] = [table.get(c.text, 0) for c in row]
    return aligned


def select_weights(chats, rows, base, joint, grid):
    quality = []
    for weight in grid:
        choices = best_candidates(rows, (1 - weight) * base + weight * joint)
        p = predict(chats, *choices, calibrate(chats, *choices))
        quality.append(evaluate(chats, p))
    center = grid[np.argmax([s for s, _ in quality])]
    return {
        vertical: float(grid[np.argmax([f[vertical] - 0.02 * (w - center) ** 2
                                        for w, (_, f) in zip(grid, quality, strict=True)])])
        for vertical in VERTICALS
    }


def mix(chats, rows, base, joint, weights):
    dense = np.repeat([weights[c.vertical] for c in chats], [len(row) for row in rows])
    return (1 - dense) * base + dense * joint


def adjusted_scores(chats, rows, scores, aligned, weight):
    results = []
    for chat, row, subset in zip(chats, rows, candidate_slices(rows), strict=True):
        values = scores[subset]
        if not len(values):
            continue
        fresh = aligned[subset]
        close = 1 - abs(float(values.max()) - 0.5)
        w = min(1.0, weight[chat.vertical] * close * 1.45)
        results.extend((1 - w) * values + w * fresh)
    return np.asarray(results)


def main():
    parser = argparse.ArgumentParser(description="Fuse joint and independent candidate predictions")
    parser.add_argument("--joint", type=Path, default=Path(".av-cache/joint-scores.npz"))
    parser.add_argument("--output", type=Path, default=Path("answer-v4.csv"))
    args = parser.parse_args()
    cache = Path(".av-cache")
    chats, rows, columns, scores, cutoffs = load_inputs(
        Path("."), cache / "reference-scores.npz", cache / "challenger-scores.npz"
    )
    saved = read_scores(args.joint, chats, rows)
    aligned = tuple(align(r, s, j["joint-native"])
                    for r, s, j in zip(rows, scores, saved, strict=True))
    weights = select_weights(chats[0], rows[0], scores[0], aligned[0], np.linspace(0, 1, 21))
    print("OOF vertical weights", weights, flush=True)
    extended = tuple(np.column_stack((x, v, s)) for x, v, s in zip(columns, scores, aligned, strict=True))
    variants = {
        "reference": scores,
        "vertical": tuple(mix(c, r, s, j, weights) for c, r, s, j in zip(chats, rows, scores, aligned)),
        "confidence-weighted": tuple(adjusted_scores(c, r, s, j, weights)
                                     for c, r, s, j in zip(chats, rows, scores, aligned)),
        "learned": stack_scores(chats, rows, extended),
    }
    results = {}
    for name, result in variants.items():
        pairs = tuple(best_candidates(r, s) for r, s in zip(rows, result, strict=True))
        thresholds = cutoffs if name == "reference" else calibrate(chats[0], *pairs[0])
        pred = tuple(predict(c, *p, thresholds) for c, p in zip(chats, pairs, strict=True))
        report(f"OOF {name}", chats[0], pred[0])
        report(f"Val {name}", chats[1], pred[1])
        results[name] = pred
    best = max(results, key=lambda n: evaluate(chats[1], results[n][1])[0])
    if best != "reference":
        print("Difference interval", paired_interval(chats[1], results["reference"][1], results[best][1]),
              flush=True)
        write_answer(args.output, chats[2], results[best][2])
        print(f"Selected {best}; wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
