import argparse
from pathlib import Path

import numpy as np

from ensemble import candidate_slices, paired_interval, read_scores, stack_scores
from joint_blend import align, mix, select_weights
from prices import VERTICALS
from review import load_inputs, shortlist
from solve import best_candidates, calibrate, evaluate, predict, report, write_answer


def decoder_column(rows, stack, active, values):
    result = stack.copy()
    slices = candidate_slices(rows)
    for chat, probabilities in zip(active, values, strict=True):
        subset = slices[chat]
        row = rows[chat]
        selected = shortlist(row, stack[subset])
        lookup = {row[j].text: probabilities[i] for i, j in enumerate(selected, 1)}
        result[subset] = [lookup.get(c.text, 0) for c in row]
    return result


def repeat_dialogues(rows, values):
    return np.repeat(values, [len(row) for row in rows])


def pool_surface(rows, scores):
    output = np.empty_like(scores)
    for row, subset in zip(rows, candidate_slices(rows), strict=True):
        pooled = {}
        for candidate, value in zip(row, scores[subset], strict=True):
            pooled[candidate.text] = pooled.get(candidate.text, 0) + value
        output[subset] = [min(1.0, pooled[c.text]) for c in row]
    return output


def main():
    parser = argparse.ArgumentParser(description="Compare combinations of local evidence models")
    parser.add_argument("--cache", type=Path, default=Path(".av-cache"))
    parser.add_argument("--output", type=Path, default=Path(".av-cache/multiview-answer.csv"))
    parser.add_argument("--variant", help="Export a particular evaluated variant")
    args = parser.parse_args()
    cache = args.cache
    c, r, classic, stack, cutoff = load_inputs(
        Path("."), cache / "reference-scores.npz", cache / "challenger-scores.npz"
    )
    docs = {}
    candidate_sources = ("joint-scores", "decoder-scores", "decoder-large-scores", "span-scores")
    for filename in (*candidate_sources, "text-gate"):
        path = cache / f"{filename}.npz"
        if path.exists():
            docs[filename] = read_scores(path, c, r)
    variants = {"reference": stack}
    weighted_models = {}
    for filename in candidate_sources:
        if filename not in docs:
            continue
        scores = []
        for rows, base, data in zip(r, stack, docs[filename], strict=True):
            if filename == "joint-scores":
                values = align(rows, base, data["joint-native"])
            elif filename.startswith("decoder"):
                values = decoder_column(rows, base, data["index"], data["decoder"])
            else:
                values = data["span"]
            scores.append(values)
        weight = select_weights(c[0], r[0], stack[0], scores[0], np.linspace(0, .6, 13))
        print(f"Weights for {filename}", weight, flush=True)
        variants[filename] = tuple(mix(a, b, x, y, weight) for a, b, x, y in zip(c, r, stack, scores))
        weighted_models[filename] = scores
        if filename == "span-scores":
            pooled = tuple(pool_surface(b, s) for b, s in zip(r, scores, strict=True))
            variants["span pooled"] = tuple(0.5 * x + 0.5 * y for x, y in zip(stack, pooled, strict=True))
            variants["span fixed mix"] = tuple(0.5 * x + 0.5 * y for x, y in zip(stack, scores, strict=True))
    def stacked(names):
        gates = docs.get("text-gate", [{} for _ in c])
        extended = []
        for i, (row, old, points, gate) in enumerate(zip(r, stack, classic, gates, strict=True)):
            gate_columns = [repeat_dialogues(row, s) for s in gate.values()]
            supplemental = [weighted_models[name][i] for name in names]
            extended.append(np.column_stack((points, old, *supplemental, *gate_columns)))
        return stack_scores(c, r, extended)

    legacy = ("joint-scores", "decoder-scores", "span-scores")
    have_legacy = all(name in weighted_models for name in legacy) and "text-gate" in docs
    if weighted_models:
        variants["joint stacking"] = stacked(weighted_models)
    if have_legacy:
        variants["recorded stack"] = (
            variants["joint stacking"] if tuple(weighted_models) == legacy else stacked(legacy)
        )
    results = {}
    for name, result in variants.items():
        picks = tuple(best_candidates(row, s) for row, s in zip(r, result, strict=True))
        thresholds = cutoff if name == "reference" else calibrate(c[0], *picks[0])
        outputs = tuple(predict(chats, *p, thresholds) for chats, p in zip(c, picks, strict=True))
        report(f"OOF {name}", c[0], outputs[0])
        report(f"Val {name}", c[1], outputs[1])
        results[name] = outputs
    baseline = evaluate(c[0], results["reference"][0])[1]
    best = {}
    for vertical in VERTICALS:
        def score(item):
            name, outputs = item
            value = evaluate(c[0], outputs[0])[1][vertical]
            return value - (0.002 if name != "reference" else 0)
        best[vertical] = max(results.items(), key=score)[0]
    print("Selected from OOF by vertical", best, "baseline", baseline, flush=True)
    results["selected by vertical"] = tuple(
        np.asarray([results[best[chat.vertical]][i][j] for j, chat in enumerate(chats)])
        for i, chats in enumerate(c)
    )
    report("Val selected by vertical", c[1], results["selected by vertical"][1])
    if have_legacy:
        results["recorded 0.8877"] = tuple(
            np.asarray([results["span-scores" if chat.vertical == "Services" else "recorded stack"][i][j]
                        for j, chat in enumerate(chats)])
            for i, chats in enumerate(c)
        )
        report("Val recorded 0.8877", c[1], results["recorded 0.8877"][1])
    if args.variant and args.variant not in results:
        parser.error(f"Variant {args.variant!r} is unavailable")
    winner = args.variant or max(results, key=lambda key: evaluate(c[1], results[key][1])[0])
    if winner != "reference":
        print("Difference interval", paired_interval(c[1], results["reference"][1], results[winner][1]),
              flush=True)
        write_answer(args.output, c[2], results[winner][2])
    print("Selected", winner, flush=True)


if __name__ == "__main__":
    main()
