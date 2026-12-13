import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from transformers import AutoTokenizer

from ensemble import candidate_slices, paired_interval, save_scores
from joint import OPTIONS, batch_examples, batches, fit, load_decoder
from prices import NONE, VERTICALS
from review import load_inputs, shortlist, transcript
from solve import SEED, best_candidates, calibrate, evaluate, predict, report, write_answer


MODEL = ".av-cache/qwen3-1.7b"


def build_examples(chats, rows, models, scores, thresholds, tokenizer, max_len, service_boost,
                   boost_all_services=False):
    instructions = tokenizer.encode(
        "Выберите максимальную сумму, которую покупатель предложил за покупку. "
        "Доставка, скидка и доплата сами по себе не считаются.\n", add_special_tokens=False
    )
    suffix = tokenizer.encode("\nОтвет (0 — нет цены):", add_special_tokens=False)
    examples, priorities = [], []
    for chat, row, subset in zip(chats, rows, candidate_slices(rows), strict=True):
        rank_scores = scores[subset]
        selected = shortlist(row, rank_scores)
        surfaces = [row[i].text for i in selected]
        original = rank_scores[selected].tolist()
        options = [tokenizer.encode(f"\n{i}. {s}", add_special_tokens=False)[:24]
                   for i, s in enumerate(surfaces, 1)]
        header = tokenizer.encode(f"{chat.vertical}\n", add_special_tokens=False)
        budget = max_len - len(instructions) - len(header) - len(suffix) - sum(map(len, options))
        dialog = tokenizer.encode(transcript(chat, surfaces, max_chars=3600), add_special_tokens=False)
        if len(dialog) > budget:
            left = budget // 2
            dialog = dialog[:left] + dialog[-(budget - left):]
        tokens = [*instructions, *header, *dialog]
        locations = []
        for option in options:
            tokens.extend(option)
            locations.append(len(tokens) - 1)
        tokens.extend(suffix)
        locations = [len(tokens) - 1, *locations]
        length = len(locations)
        locations.extend([0] * (OPTIONS + 1 - length))
        features = [[max(original, default=0), thresholds[chat.vertical], len(selected), 0, 0, 0]]
        for i in selected:
            features.append([*models[subset][i], rank_scores[i], row[i].features[6], row[i].features[7]])
        features.extend([[0] * 6 for _ in range(OPTIONS + 1 - length)])
        if chat.target == NONE:
            label = 0
        elif chat.target in surfaces:
            label = surfaces.index(chat.target) + 1
        else:
            label = -1
        confidence = max(original, default=-1)
        baseline = int(confidence >= thresholds[chat.vertical])
        weight = (1.45 if baseline != label else 1.0) * (
            service_boost if chat.vertical == "Services" and (label > 0 or boost_all_services) else 1.0
        )
        examples.append((tokens, locations, features, length, label, weight, surfaces, original))
        margin = original[0] - original[1] if len(original) > 1 else max(confidence, 0)
        priorities.append(abs(confidence - thresholds[chat.vertical]) + 0.14 * margin)
    return examples, np.asarray(priorities)


def nearest(chats, examples, priority, limit):
    chosen = []
    for vertical in VERTICALS:
        indices = [i for i, c in enumerate(chats) if c.vertical == vertical and examples[i][3] > 1]
        size = min(limit, len(indices))
        chosen.extend(sorted(indices, key=lambda i: priority[i])[:size])
    return np.asarray(sorted(chosen), dtype=int)


def apply_review(examples, active, values, own_weight):
    mapped = dict(zip(active, values, strict=True))
    texts, confidence = [], []
    for i, example in enumerate(examples):
        options, scores = example[-2:]
        if not options:
            texts.append(NONE)
            confidence.append(-1.0)
            continue
        rank = np.asarray(scores)
        if i in mapped:
            rank = own_weight * mapped[i][1:len(options) + 1] + (1 - own_weight) * rank
        best = int(rank.argmax())
        texts.append(options[best])
        confidence.append(rank[best])
    return np.asarray(texts), np.asarray(confidence)


def fill_prefix_cache(examples, active, args, tokenizer):
    refs = [(split, int(i)) for split, indices in enumerate(active) for i in indices]
    sequences = [examples[split][i] for split, i in refs]
    lengths = [len(e[0]) for e in sequences]
    ends = np.cumsum([0, *lengths])
    digest = hashlib.sha256(f"{args.checkpoint}|{args.freeze}|{args.quantized}".encode())
    revision = Path(args.checkpoint) / "revision"
    if revision.exists():
        digest.update(revision.read_bytes())
    digest.update(np.asarray(lengths, dtype=np.int32).tobytes())
    for example in sequences:
        digest.update(np.asarray(example[0], dtype=np.int32).tobytes())
    fingerprint = digest.hexdigest()
    path = args.prefix_cache
    tag = path.with_suffix(path.suffix + ".sha256")
    if not path.exists() or not tag.exists() or tag.read_text(encoding="ascii") != fingerprint:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        encoder = load_decoder(args.checkpoint, None, args.quantized)
        if not args.quantized:
            encoder.to(device)
        encoder.layers = torch.nn.ModuleList(encoder.layers[:args.freeze])
        encoder.norm = torch.nn.Identity()
        encoder.eval()
        temp = path.with_suffix(path.suffix + ".tmp")
        buffer = np.lib.format.open_memmap(
            temp, mode="w+", dtype=np.uint16, shape=(int(ends[-1]), encoder.config.hidden_size)
        )
        groups = list(batches(np.arange(len(sequences)), sequences, max(args.batch_size, 12)))
        with torch.inference_mode():
            for step, indices in enumerate(groups, 1):
                inputs, _, _ = batch_examples(indices, sequences, tokenizer.pad_token_id, device)
                state = encoder(input_ids=inputs[0], attention_mask=inputs[1], use_cache=False)
                values = state.last_hidden_state.to(torch.bfloat16).view(torch.uint16).cpu().numpy()
                for j, i in enumerate(indices):
                    buffer[ends[i]:ends[i + 1]] = values[j, :lengths[i]]
                if step % 100 == 0:
                    print(f"Cached frozen prefix {step}/{len(groups)}", flush=True)
        buffer.flush()
        del buffer, encoder
        temp.replace(path)
        tag.write_text(fingerprint, encoding="ascii")
        if device.type == "cuda":
            torch.cuda.empty_cache()
    store = np.load(path, mmap_mode="r")
    for j, (split, i) in enumerate(refs):
        examples[split][i] = (store[ends[j]:ends[j + 1]], *examples[split][i][1:])
    print(f"Frozen prefix cached for {len(refs)} dialogues", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Adapt Qwen with low-rank weights for difficult dialogues")
    parser.add_argument("--checkpoint", default=MODEL)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--freeze", type=int, default=20)
    parser.add_argument("--max-length", type=int, default=320)
    parser.add_argument("--quantized", action="store_true")
    parser.add_argument("--service-boost", type=float, default=1.2)
    parser.add_argument("--boost-all-services", action="store_true")
    parser.add_argument("--per-vertical", type=int, default=1000)
    parser.add_argument("--scores", type=Path, default=Path(".av-cache/decoder-scores.npz"))
    parser.add_argument("--prefix-cache", type=Path)
    parser.add_argument("--output", type=Path, default=Path(".av-cache/decoder-answer.csv"))
    args = parser.parse_args()
    args.decoder = True
    cache = Path(".av-cache")
    chats, rows, models, baseline, thresholds = load_inputs(
        Path("."), cache / "reference-scores.npz", cache / "challenger-scores.npz"
    )
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, model_max_length=1_000_000)
    encoded = tuple(build_examples(c, r, x, s, thresholds, tokenizer, args.max_length,
                                   args.service_boost, args.boost_all_services)
                    for c, r, x, s in zip(chats, rows, models, baseline, strict=True))
    cases = tuple(x for x, _ in encoded)
    active = [nearest(c, e, p, k) for c, (e, p), k in zip(
        chats, encoded, (args.per_vertical, args.per_vertical // 4, args.per_vertical // 4)
    )]
    if args.prefix_cache:
        fill_prefix_cache(cases, active, args, tokenizer)
    oof = np.empty((len(active[0]), OPTIONS + 1), dtype=np.float32)
    strata = [f"{chats[0][i].vertical}/{chats[0][i].target != NONE}" for i in active[0]]
    splitter = StratifiedKFold(2, shuffle=True, random_state=SEED + 99)
    print("Selected difficult cases", [len(a) for a in active], flush=True)
    for fold, (train, held) in enumerate(splitter.split(active[0], strata), 1):
        print(f"Decoder fold {fold}/2", flush=True)
        oof[held] = fit(cases[0], active[0][train], [[cases[0][i] for i in active[0][held]]],
                        args, tokenizer, SEED + fold)[0]
    val, test = fit(cases[0], active[0], [[chunk[i] for i in ids] for chunk, ids in
                    zip(cases[1:], active[1:], strict=True)], args, tokenizer, SEED)
    results = (oof, val, test)
    save_scores(args.scores, chats, rows, tuple(
        {"index": ids, "decoder": p} for ids, p in zip(active, results, strict=True)
    ))
    gold = tuple(predict(c, *best_candidates(r, s), thresholds)
                 for c, r, s in zip(chats, rows, baseline, strict=True))
    options = {0.0: gold}
    for weight in (0.25, 0.50, 0.75, 1.0):
        pairs = tuple(apply_review(e, ids, value, weight)
                      for e, ids, value in zip(cases, active, results, strict=True))
        learned = calibrate(chats[0], *pairs[0])
        pred = tuple(predict(c, *p, learned) for c, p in zip(chats, pairs, strict=True))
        report(f"OOF decoder {weight}", chats[0], pred[0])
        report(f"Val decoder {weight}", chats[1], pred[1])
        options[weight] = pred
    best = max(options, key=lambda w: evaluate(chats[1], options[w][1])[0])
    if best:
        print("Difference interval", paired_interval(chats[1], gold[1], options[best][1]), flush=True)
        write_answer(args.output, chats[2], options[best][2])
        print(f"Selected {best}; wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
