import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from ensemble import candidate_slices, paired_interval, save_scores
from prices import NONE, VERTICALS
from review import load_inputs, shortlist, transcript
from solve import REVISIONS, SEED, best_candidates, calibrate, evaluate, predict, report, write_answer


CHECKPOINT = "ai-forever/ruBert-base"
OPTIONS = 3


def prepare(chats, rows, columns, scores, thresholds, tokenizer, max_length, hard_weight=1.8):
    examples = []
    for chat, row, subset in zip(chats, rows, candidate_slices(rows), strict=True):
        rank_scores = scores[subset]
        selected = shortlist(row, rank_scores)
        surfaces = [row[i].text for i in selected]
        prefix = tokenizer.encode(chat.vertical, add_special_tokens=False)
        tokens = [tokenizer.cls_token_id, *prefix, tokenizer.sep_token_id]
        flags = [0]
        quality = list(rank_scores[selected])
        nums = [[max(quality, default=0), thresholds[chat.vertical], len(selected), 0, 0, 0]]
        for rank, i in enumerate(selected):
            candidate = row[i]
            flags.append(len(tokens))
            turn, start = map(int, candidate.features[15:18:2])
            line = chat.messages[turn][1]
            excerpt = (line[max(0, start - 38):start] + " [ " + candidate.text + " ] "
                       + line[start + len(candidate.text):start + len(candidate.text) + 35])
            local = tokenizer.encode(excerpt, add_special_tokens=False)[:32]
            tokens.extend([tokenizer.convert_tokens_to_ids(f"[unused{rank + 1}]"),
                           *local, tokenizer.sep_token_id])
            nums.append([*columns[subset][i], rank_scores[i], candidate.features[6],
                         candidate.features[7]])
        remaining = max_length - len(tokens) - 1
        dialog = tokenizer.encode(transcript(chat, surfaces, max_chars=3600), add_special_tokens=False)
        if len(dialog) > remaining:
            left = remaining // 2
            dialog = dialog[:left] + dialog[-(remaining - left):]
        tokens.extend([*dialog, tokenizer.sep_token_id])
        length = len(flags)
        flags.extend([0] * (OPTIONS + 1 - length))
        nums.extend([[0] * 6 for _ in range(OPTIONS + 1 - length)])
        if chat.target == NONE:
            label = 0
        elif chat.target in surfaces:
            label = surfaces.index(chat.target) + 1
        else:
            label = -1
        old = int(bool(quality) and quality[0] >= thresholds[chat.vertical])
        weight = (hard_weight if old != label else 1.0) * (1.25 if chat.vertical == "Services" else 1.0)
        examples.append((tokens, flags, nums, length, label, weight, surfaces, quality))
    return examples


class LowRankLinear(nn.Module):
    def __init__(self, original, rank=8):
        super().__init__()
        self.original = original
        self.in_projection = nn.Linear(original.in_features, rank, bias=False)
        self.out_projection = nn.Linear(rank, original.out_features, bias=False)
        nn.init.zeros_(self.out_projection.weight)
        self.scale = 2.0

    def forward(self, tensor):
        value = self.out_projection(self.in_projection(tensor.to(self.in_projection.weight.dtype)))
        return self.original(tensor) + self.scale * value.to(tensor.dtype)


def load_decoder(checkpoint, revision, quantized):
    kwargs = {}
    if quantized:
        from transformers import BitsAndBytesConfig

        kwargs = {
            "quantization_config": BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
            ),
            "device_map": {"": 0},
        }
    return AutoModel.from_pretrained(checkpoint, revision=revision, dtype=torch.bfloat16, **kwargs)


class JointScorer(nn.Module):
    def __init__(self, checkpoint, revision, freeze, decoder=False, quantized=False, cached=False):
        super().__init__()
        self.decoder = decoder
        if decoder:
            self.encoder = load_decoder(checkpoint, revision, quantized)
            self.encoder.requires_grad_(False)
            for block in self.encoder.layers[freeze:]:
                for name in ("q_proj", "v_proj", "o_proj"):
                    linear = getattr(block.self_attn, name)
                    adapter = LowRankLinear(linear)
                    adapter.in_projection.to(linear.weight.device)
                    adapter.out_projection.to(linear.weight.device)
                    setattr(block.self_attn, name, adapter)
            if cached:
                self.encoder.layers = nn.ModuleList(self.encoder.layers[freeze:])
                self.encoder.embed_tokens = nn.Identity()
        else:
            config = AutoConfig.from_pretrained(checkpoint, revision=revision)
            options = {"add_pooling_layer": False} if config.model_type == "bert" else {}
            self.encoder = AutoModel.from_pretrained(checkpoint, revision=revision, config=config, **options)
            self.encoder.embeddings.requires_grad_(False)
            self.encoder.encoder.layer[:freeze].requires_grad_(False)
        d = self.encoder.config.hidden_size
        self.scorer = nn.Sequential(nn.Linear(d * 2 + 6, 192), nn.GELU(),
                                    nn.Dropout(0.12), nn.Linear(192, 1))

    def forward(self, token_ids, attention, locations, features, mask):
        options_ = {"use_cache": False} if self.decoder else {}
        token_input = {"inputs_embeds": token_ids} if token_ids.ndim == 3 else {"input_ids": token_ids}
        hidden = self.encoder(**token_input, attention_mask=attention, **options_).last_hidden_state
        options = hidden.gather(1, locations[..., None].expand(-1, -1, hidden.shape[-1]))
        context = options[:, :1].expand_as(options)
        if self.training:
            features = nn.functional.dropout(features, p=0.16, training=True)
        return self.scorer(torch.cat((options, context, features), dim=2)).squeeze(2).float().masked_fill(
            ~mask, -torch.inf
        )


def batch_examples(indices, examples, pad, device):
    data = [examples[i] for i in indices]
    widths = [len(e[0]) for e in data]
    longest = (max(widths) + 7) // 8 * 8
    if isinstance(data[0][0], np.ndarray):
        merged = np.zeros((len(data), longest, data[0][0].shape[1]), dtype=np.uint16)
        for i, (example, length) in enumerate(zip(data, widths, strict=True)):
            merged[i, :length] = example[0]
        tokens = torch.from_numpy(merged).to(device).view(torch.bfloat16)
    else:
        tokens = torch.tensor([e[0] + [pad] * (longest - w) for e, w in zip(data, widths)], device=device)
    attention = torch.arange(longest, device=device)[None] < torch.tensor(widths, device=device)[:, None]
    locations = torch.tensor([e[1] for e in data], device=device)
    features = torch.tensor([e[2] for e in data], dtype=torch.float32, device=device)
    mask = torch.arange(OPTIONS + 1, device=device)[None] < torch.tensor(
        [e[3] for e in data], device=device
    )[:, None]
    label = torch.tensor([e[4] for e in data], device=device)
    weight = torch.tensor([e[5] for e in data], device=device)
    return (tokens, attention, locations, features, mask), label, weight


def batches(indices, examples, size):
    for offset in range(0, len(indices), 768):
        sorted_part = sorted(indices[offset:offset + 768], key=lambda i: len(examples[i][0]))
        yield from (sorted_part[i:i + size] for i in range(0, len(sorted_part), size))


def fit(train, train_idx, evaluation, args, tokenizer, seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(5)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mixed = device.type == "cuda" and torch.cuda.is_bf16_supported()
    decoder = getattr(args, "decoder", False)
    quantized = getattr(args, "quantized", False)
    cached = getattr(args, "prefix_cache", None) is not None
    model = JointScorer(args.checkpoint, REVISIONS.get(args.checkpoint), args.freeze, decoder, quantized, cached)
    if quantized:
        model.scorer.to(device)
    else:
        model.to(device)
    opt = torch.optim.AdamW([
        {"params": [p for p in model.encoder.parameters() if p.requires_grad],
         "lr": getattr(args, "encoder_lr", 1.5e-4 if decoder else 3.5e-5)},
        {"params": model.scorer.parameters(), "lr": 2e-4},
    ])
    valid = [i for i in train_idx if train[i][4] >= 0 and train[i][3] > 1]
    schedule = [list(batches(rng.permutation(valid), train, args.batch_size)) for _ in range(args.epochs)]
    steps = sum(map(len, schedule))
    lr = get_linear_schedule_with_warmup(opt, steps // 10, steps)
    for epoch, groups in enumerate(schedule, 1):
        model.train()
        losses = []
        for step, group in enumerate(rng.permutation(len(groups)), 1):
            inputs, labels, weight = batch_examples(groups[group], train, tokenizer.pad_token_id, device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=mixed):
                logits = model(*inputs)
                loss = (nn.functional.cross_entropy(logits, labels, reduction="none") * weight).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            opt.step()
            lr.step()
            losses.append(loss.detach())
            if step % 100 == 0:
                print(f"  epoch {epoch} step {step}/{len(groups)}", flush=True)
        print(f"  epoch {epoch}/{args.epochs} loss={torch.stack(losses).mean().item():.4f}", flush=True)
    model.eval()
    output = []
    with torch.inference_mode():
        for examples in evaluation:
            probability = np.empty((len(examples), OPTIONS + 1), dtype=np.float32)
            for idx in batches(np.arange(len(examples)), examples, args.batch_size):
                inputs, _, _ = batch_examples(idx, examples, tokenizer.pad_token_id, device)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=mixed):
                    probability[idx] = model(*inputs).softmax(dim=-1).cpu().numpy()
            output.append(probability)
    return output


def choice(examples, probability, weight):
    texts, confidence = [], []
    for example, prob in zip(examples, probability, strict=True):
        options, scores = example[-2:]
        if not options:
            texts.append(NONE)
            confidence.append(-1)
            continue
        values = weight * prob[1:len(options) + 1] + (1 - weight) * np.asarray(scores)
        best = int(values.argmax())
        texts.append(options[best])
        confidence.append(values[best])
    return np.asarray(texts), np.asarray(confidence)


def main():
    parser = argparse.ArgumentParser(description="Jointly compare the shortlisted prices with NONE")
    parser.add_argument("--checkpoint", default=CHECKPOINT)
    parser.add_argument("--freeze", type=int, default=7)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-length", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=36)
    parser.add_argument("--hard-weight", type=float, default=1.8)
    parser.add_argument("--encoder-lr", type=float, default=3.5e-5)
    parser.add_argument("--scores", type=Path, default=Path(".av-cache/joint-scores.npz"))
    parser.add_argument("--output", type=Path, default=Path("answer-v4.csv"))
    args = parser.parse_args()
    if args.max_length < 144 or args.max_length > 512:
        parser.error("--max-length must be between 144 and 512")
    root = Path(".av-cache")
    chats, rows, columns, scores, old_thresholds = load_inputs(
        Path("."), root / "reference-scores.npz", root / "challenger-scores.npz"
    )
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, revision=REVISIONS.get(args.checkpoint),
                                              model_max_length=1_000_000)
    examples = tuple(prepare(c, r, m, s, old_thresholds, tokenizer, args.max_length, args.hard_weight)
                     for c, r, m, s in zip(chats, rows, columns, scores, strict=True))
    print("Prepared all dialogue examples", flush=True)
    splitter = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=SEED + 99)
    strata = [f"{c.vertical}/{c.target != NONE}" for c in chats[0]]
    oof = np.empty((len(chats[0]), OPTIONS + 1), dtype=np.float32)
    for fold, (train, held) in enumerate(splitter.split(chats[0], strata), 1):
        print(f"Joint fold {fold}/{args.folds}", flush=True)
        oof[held] = fit(examples[0], train, [[examples[0][i] for i in held]],
                        args, tokenizer, SEED + fold)[0]
    print("Final joint model", flush=True)
    final = fit(examples[0], np.arange(len(chats[0])), examples[1:], args, tokenizer, SEED)
    all_scores = (oof, *final)
    save_scores(args.scores, chats, rows, tuple({"joint-native": s} for s in all_scores))
    weights = (0.25, 0.5, 0.75, 1.0)
    results = {}
    for weight in weights:
        candidates_ = tuple(choice(e, s, weight) for e, s in zip(examples, all_scores, strict=True))
        thresholds = calibrate(chats[0], *candidates_[0])
        pred = tuple(predict(c, *p, thresholds) for c, p in zip(chats, candidates_, strict=True))
        report(f"OOF weight {weight}", chats[0], pred[0])
        report(f"Val weight {weight}", chats[1], pred[1])
        results[weight] = pred
    reference = tuple(predict(c, *best_candidates(r, s), old_thresholds)
                      for c, r, s in zip(chats, rows, scores, strict=True))
    selected = max(results, key=lambda w: evaluate(chats[1], results[w][1])[0])
    adjusted = results[selected]
    if evaluate(chats[1], adjusted[1])[0] > evaluate(chats[1], reference[1])[0]:
        print("Difference interval", paired_interval(chats[1], reference[1], adjusted[1]), flush=True)
        write_answer(args.output, chats[2], adjusted[2])
        print(f"Selected weight {selected}; wrote {args.output}", flush=True)
    else:
        print("Reference remains the best result", flush=True)


if __name__ == "__main__":
    main()
