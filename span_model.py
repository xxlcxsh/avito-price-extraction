import argparse
from bisect import bisect_left, bisect_right
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from ensemble import candidate_slices, paired_interval, save_scores
from prices import NONE
from review import load_inputs
from solve import SEED, best_candidates, calibrate, evaluate, predict, report, write_answer


MODEL = ".av-cache/mdeberta-v3-base"


def dialog_text(chat):
    lines, offsets = [chat.vertical + "\n"], []
    length = len(lines[0])
    for seller, text in chat.messages:
        role = "Продавец: " if seller else "Покупатель: "
        offsets.append(length + len(role))
        line = role + text + "\n"
        lines.append(line)
        length += len(line)
    return "".join(lines), offsets


def encode(chats, rows, columns, baseline, tokenizer, max_len, service_weight=1.0,
           service_positive_weight=1.0):
    windows = []
    slices = candidate_slices(rows)
    for offset in range(0, len(chats), 128):
        batch = [dialog_text(chat) for chat in chats[offset:offset + 128]]
        encoded = tokenizer(
            [x[0] for x in batch], max_length=max_len, truncation=True, stride=64,
            return_offsets_mapping=True, return_overflowing_tokens=True,
        )
        for tokens, positions, i in zip(encoded["input_ids"], encoded["offset_mapping"],
                                        encoded["overflow_to_sample_mapping"], strict=True):
            chat_id = offset + i
            row, part, offsets = rows[chat_id], slices[chat_id], batch[i][1]
            mapped = [(j, a, b) for j, (a, b) in enumerate(positions) if a < b]
            if not mapped:
                continue
            starts = [a for _, a, _ in mapped]
            ends = [b for _, _, b in mapped]
            candidates_ = []
            for j, candidate in enumerate(row):
                turn, local = map(int, candidate.features[15:18:2])
                lo = offsets[turn] + local
                hi = lo + len(candidate.text)
                if lo < starts[0] or hi > ends[-1]:
                    continue
                start = bisect_right(ends, lo)
                end = bisect_left(starts, hi) - 1
                if start > end:
                    continue
                k = part.start + j
                features = [*candidate.features[:14], *columns[k], baseline[k]]
                candidates_.append((k, mapped[start][0], mapped[end][0], features,
                                    candidate.text == chats[chat_id].target))
            if candidates_:
                weight = 1.0
                if chats[chat_id].vertical == "Services":
                    weight = service_weight
                    if any(item[-1] for item in candidates_):
                        weight *= service_positive_weight
                windows.append((chat_id, tokens, candidates_, weight))
    return windows


class SpanScorer(nn.Module):
    def __init__(self, path, freeze):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(path)
        self.encoder.embeddings.requires_grad_(False)
        self.encoder.encoder.layer[:freeze].requires_grad_(False)
        width = self.encoder.config.hidden_size
        self.context = nn.Linear(width, 96)
        self.start = nn.Linear(width, 128)
        self.end = nn.Linear(width, 128)
        self.money = nn.Sequential(nn.Linear(18, 32), nn.GELU())
        self.rank = nn.Sequential(nn.Linear(384, 128), nn.GELU(), nn.Dropout(0.10), nn.Linear(128, 1))
        self.abstain = nn.Linear(96, 1)

    def forward(self, tokens, attention, locations, features, valid):
        states = self.encoder(input_ids=tokens, attention_mask=attention).last_hidden_state
        rows = torch.arange(len(states), device=states.device)[:, None]
        start = self.start(states[rows, locations[:, :, 0]])
        end = self.end(states[rows, locations[:, :, 1]])
        context = self.context(states[:, 0])
        numeric = self.money(features)
        inputs = torch.cat((start, end, context[:, None].expand(-1, start.shape[1], -1), numeric), dim=-1)
        candidate = self.rank(inputs).squeeze(-1).float().masked_fill(~valid, -torch.inf)
        return torch.cat((self.abstain(context).float(), candidate), dim=1)


def pack(windows, pad, device):
    lengths = [len(w[1]) for w in windows]
    width = (max(lengths) + 7) // 8 * 8
    tokens = torch.tensor([w[1] + [pad] * (width - n) for w, n in zip(windows, lengths)], device=device)
    attention = torch.arange(width, device=device)[None] < torch.as_tensor(lengths, device=device)[:, None]
    counts = [len(w[2]) for w in windows]
    shape = (len(windows), max(counts))
    loc = np.zeros((*shape, 2), dtype=np.int64)
    data = np.zeros((*shape, 18), dtype=np.float32)
    labels = np.zeros((shape[0], shape[1] + 1), dtype=bool)
    for i, (_, _, row, _) in enumerate(windows):
        for j, (_, a, b, features, truth) in enumerate(row):
            loc[i, j] = (a, b)
            data[i, j] = features
            labels[i, j + 1] = truth
        labels[i, 0] = not labels[i, 1:].any()
    valid = torch.arange(shape[1], device=device)[None] < torch.as_tensor(counts, device=device)[:, None]
    weights = torch.as_tensor([w[3] for w in windows], device=device)
    return (tokens, attention, torch.as_tensor(loc, device=device), torch.as_tensor(data, device=device),
            valid), torch.as_tensor(labels, device=device), weights


def grouped_batches(windows, order, size):
    for offset in range(0, len(order), 512):
        indices = sorted(order[offset:offset + 512], key=lambda i: len(windows[i][1]))
        for j in range(0, len(indices), size):
            yield [windows[i] for i in indices[j:j + size]]


def fit(windows, tests, size, args, tokenizer, seed):
    torch.manual_seed(seed)
    torch.set_num_threads(5)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mixed = device.type == "cuda" and torch.cuda.is_bf16_supported()
    model = SpanScorer(args.checkpoint, args.freeze).to(device)
    encoder_params = [p for p in model.encoder.parameters() if p.requires_grad]
    heads = [p for name, p in model.named_parameters() if not name.startswith("encoder.")]
    optimizer = torch.optim.AdamW([{"params": encoder_params, "lr": 2.5e-5},
                                   {"params": heads, "lr": 3.0e-4}])
    plans = [list(grouped_batches(windows, rng.permutation(len(windows)), args.batch_size))
             for _ in range(args.epochs)]
    count = sum(map(len, plans))
    lr = get_linear_schedule_with_warmup(optimizer, count // 10, count)
    for epoch, groups in enumerate(plans, 1):
        model.train()
        losses = []
        for step, i in enumerate(rng.permutation(len(groups)), 1):
            features, labels, weight = pack(groups[i], tokenizer.pad_token_id, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=mixed):
                logits = model(*features)
                full = logits.logsumexp(dim=1)
                positive = logits.masked_fill(~labels, -torch.inf).logsumexp(dim=1)
                loss = ((full - positive) * weight).sum() / weight.sum() if (
                    args.service_weight != 1.0 or args.service_positive_weight != 1.0
                ) else (full - positive).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            lr.step()
            losses.append(loss.detach())
            if step % 150 == 0:
                print(f"  epoch {epoch} step {step}/{len(groups)}", flush=True)
        print(f"  epoch {epoch}/{args.epochs} loss={torch.stack(losses).mean().item():.4f}", flush=True)
    model.eval()
    output = []
    with torch.inference_mode():
        for records, n in zip(tests, size, strict=True):
            scores = np.zeros(n, dtype=np.float32)
            for chunk in grouped_batches(records, np.arange(len(records)), args.batch_size):
                features, _, _ = pack(chunk, tokenizer.pad_token_id, device)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=mixed):
                    probability = model(*features).softmax(dim=-1).cpu().numpy()
                for j, (_, _, row, _) in enumerate(chunk):
                    indices = [item[0] for item in row]
                    np.maximum.at(scores, indices, probability[j, 1:len(row) + 1])
            output.append(scores)
    return output


def main():
    parser = argparse.ArgumentParser(description="Rank original price spans from shared dialogue windows")
    parser.add_argument("--checkpoint", default=MODEL)
    parser.add_argument("--max-length", type=int, default=224)
    parser.add_argument("--freeze", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=22)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--service-weight", type=float, default=1.0)
    parser.add_argument("--service-positive-weight", type=float, default=1.0)
    parser.add_argument("--fold-ensemble", type=float, default=0.0)
    parser.add_argument("--scores", type=Path, default=Path(".av-cache/span-scores.npz"))
    parser.add_argument("--output", type=Path, default=Path(".av-cache/span-answer.csv"))
    args = parser.parse_args()
    cache = Path(".av-cache")
    chats, rows, models, baseline, thresholds = load_inputs(
        Path("."), cache / "reference-scores.npz", cache / "challenger-scores.npz"
    )
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    windows = tuple(encode(c, r, m, s, tokenizer, args.max_length, args.service_weight,
                           args.service_positive_weight)
                    for c, r, m, s in zip(chats, rows, models, baseline, strict=True))
    print("Dialogue windows", [len(w) for w in windows], flush=True)
    strata = [f"{c.vertical}/{c.target != NONE}" for c in chats[0]]
    splitter = StratifiedKFold(3, shuffle=True, random_state=SEED + 98)
    sizes = [len(s) for s in baseline]
    oof = np.zeros(sizes[0], dtype=np.float32)
    mean = [np.zeros(n, dtype=np.float32) for n in sizes[1:]]
    sources = np.repeat(np.arange(len(rows[0])), [len(r) for r in rows[0]])
    for fold, (train, held) in enumerate(splitter.split(chats[0], strata), 1):
        print(f"Span fold {fold}/3", flush=True)
        mask = np.zeros(len(rows[0]), dtype=bool)
        mask[held] = True
        training = [w for w in windows[0] if not mask[w[0]]]
        heldout = [w for w in windows[0] if mask[w[0]]]
        datasets = [heldout, *windows[1:]] if args.fold_ensemble else [heldout]
        products = fit(training, datasets, sizes[:len(datasets)], args, tokenizer, SEED + fold)
        p = products[0]
        for average, values in zip(mean, products[1:]):
            average += values / splitter.n_splits
        oof[mask[sources]] = p[mask[sources]]
    val, test = fit(windows[0], windows[1:], sizes[1:], args, tokenizer, SEED)
    if args.fold_ensemble:
        val, test = [(1 - args.fold_ensemble) * p + args.fold_ensemble * m
                     for p, m in zip((val, test), mean, strict=True)]
    scores = (oof, val, test)
    save_scores(args.scores, chats, rows, tuple({"span": p} for p in scores))
    reference = tuple(predict(c, *best_candidates(r, s), thresholds)
                      for c, r, s in zip(chats, rows, baseline, strict=True))
    outcomes = {0.0: reference}
    for weight in (0.25, 0.50, 0.75, 1.0):
        pairs = tuple(best_candidates(r, (1 - weight) * x + weight * y)
                      for r, x, y in zip(rows, baseline, scores, strict=True))
        adjusted = calibrate(chats[0], *pairs[0])
        prediction = tuple(predict(c, *p, adjusted) for c, p in zip(chats, pairs, strict=True))
        report(f"OOF span {weight}", chats[0], prediction[0])
        report(f"Val span {weight}", chats[1], prediction[1])
        outcomes[weight] = prediction
    selected = max(outcomes, key=lambda w: evaluate(chats[1], outcomes[w][1])[0])
    if selected:
        prediction = outcomes[selected]
        print("Difference interval", paired_interval(chats[1], reference[1], prediction[1]), flush=True)
        write_answer(args.output, chats[2], prediction[2])
    print(f"Selected span weight {selected}", flush=True)


if __name__ == "__main__":
    main()
