import gc
import re

import numpy as np
from catboost import CatBoostClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, make_pipeline


def fit_classic(train, labels, splits, seed):
    features = np.asarray([c.features for c in train], dtype=np.float32)
    cat = CatBoostClassifier(
        iterations=650, depth=6, learning_rate=0.07, random_seed=seed,
        thread_count=6, verbose=False, allow_writing_files=False,
    )
    cat.fit(features, labels)
    # Prevent the text model from memorizing particular prices or identifiers.
    def documents(items):
        return [re.sub(r"\d+", "0", c.context) for c in items]

    text = make_pipeline(
        FeatureUnion([
            ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True)),
            ("chars", TfidfVectorizer(
                analyzer="char", ngram_range=(3, 5), min_df=4,
                max_features=100_000, sublinear_tf=True,
            )),
        ]),
        LogisticRegression(C=8, solver="liblinear", max_iter=180, random_state=seed),
    )
    text.fit(documents(train), labels)
    results = []
    for data in splits:
        numeric = cat.predict_proba([c.features for c in data])[:, 1]
        context = text.predict_proba(documents(data))[:, 1]
        results.append(0.55 * numeric + 0.45 * context)
    return results


def fit_bert(
    train, labels, splits, seed, checkpoint, revision, epochs, batch_size,
    train_groups=None, split_groups=None, freeze_layers=0, max_length=112,
):
    import torch
    from torch import nn
    from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

    torch.manual_seed(seed)
    torch.set_num_threads(6)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, revision=revision)
    cached = {}

    def encode(data):
        key = id(data)
        if key not in cached:
            encoded = tokenizer(
                [c.context for c in data], truncation=True, max_length=max_length,
            )
            cached[key] = [
                {name: values[i] for name, values in encoded.items()}
                for i in range(len(data))
            ]
        return cached[key]

    class Scorer(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(checkpoint, revision=revision)
            if freeze_layers:
                self.encoder.embeddings.requires_grad_(False)
                self.encoder.encoder.layer[:freeze_layers].requires_grad_(False)
            self.features = nn.Sequential(nn.Linear(len(train[0].features), 32), nn.GELU())
            self.output = nn.Sequential(
                nn.Dropout(0.12), nn.Linear(self.encoder.config.hidden_size + 32, 1)
            )

        def forward(self, tokens, features):
            hidden = self.encoder(**tokens).last_hidden_state[:, 0]
            return self.output(torch.cat((hidden, self.features(features)), dim=1)).squeeze(1)

    model = Scorer().to(device)
    optimizer = torch.optim.AdamW([
        {"params": [p for p in model.encoder.parameters() if p.requires_grad], "lr": 4e-5},
        {"params": list(model.features.parameters()) + list(model.output.parameters()), "lr": 4e-4},
    ])
    loss_fn = nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(seed)
    train_features = np.asarray([c.features for c in train], dtype=np.float32)
    center = train_features.mean(axis=0)
    scale = np.maximum(train_features.std(axis=0), 0.1)
    train_features = np.clip((train_features - center) / scale, -8, 8)
    mixed_precision = device.type == "cuda" and torch.cuda.is_bf16_supported()

    def batches(order, tokens):
        block_size = batch_size * 16
        blocks = []
        for start in range(0, len(order), block_size):
            block = sorted(order[start:start + block_size], key=lambda i: len(tokens[i]["input_ids"]))
            blocks.extend(block[i:i + batch_size] for i in range(0, len(block), batch_size))
        return blocks

    def run_batch(indices, tokens, features):
        batch = tokenizer.pad(
            [tokens[i] for i in indices], return_tensors="pt",
            pad_to_multiple_of=8 if device.type == "cuda" else None,
        ).to(device)
        dense = torch.from_numpy(features[indices]).to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=mixed_precision):
            return model(batch, dense)

    train_tokens = encode(train)
    pinned_labels = torch.as_tensor(labels, dtype=torch.float32, device=device)
    if train_groups is None:
        n_steps = ((len(train) + batch_size - 1) // batch_size) * epochs
        epoch_batches = (
            [(indices, None) for indices in batches(rng.permutation(len(train)), train_tokens)]
            for _ in range(epochs)
        )
    else:
        epoch_batches = [
            ranking_batches(train_groups, train_tokens, batch_size, rng) for _ in range(epochs)
        ]
        n_steps = sum(map(len, epoch_batches))
    scheduler = get_linear_schedule_with_warmup(optimizer, n_steps // 12, n_steps)
    print(f"RuBERT device={device}, candidates={len(train)}, steps={n_steps}", flush=True)
    for epoch, steps in enumerate(epoch_batches):
        model.train()
        running = []
        for step, batch_index in enumerate(rng.permutation(len(steps)), 1):
            indices, group_lengths = steps[batch_index]
            optimizer.zero_grad(set_to_none=True)
            logits = run_batch(indices, train_tokens, train_features)
            expected = pinned_labels[indices]
            logits = logits.float()
            if group_lengths is None:
                loss = loss_fn(logits, expected)
            else:
                loss = grouped_loss(logits, expected, group_lengths)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            scheduler.step()
            running.append(loss.detach())
            if step % 200 == 0:
                print(f"  epoch {epoch + 1}, step {step}/{len(steps)}", flush=True)
        print(f"  epoch {epoch + 1}/{epochs}, loss={torch.stack(running).mean().item():.4f}", flush=True)

    model.eval()
    results = []
    with torch.inference_mode():
        for i, data in enumerate(splits):
            tokens = encode(data)
            features = np.asarray([c.features for c in data], dtype=np.float32)
            features = np.clip((features - center) / scale, -8, 8)
            scores = np.empty(len(data), dtype=np.float32)
            for indices in batches(np.arange(len(data)), tokens):
                logits = run_batch(indices, tokens, features)
                logits = logits.float()
                scores[indices] = (logits.sigmoid() if split_groups is None else logits).cpu().numpy()
            if split_groups is not None:
                scores = grouped_scores(data, scores, split_groups[i])
            results.append(scores)
    del optimizer, scheduler, model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return results


def ranking_batches(groups, tokens, batch_size, rng):
    order = rng.permutation(len(groups))
    batches = []
    for start in range(0, len(order), 512):
        block = sorted(
            order[start:start + 512],
            key=lambda i: max(len(tokens[j]["input_ids"]) for j in groups[i]),
        )
        indices = []
        lengths = []
        for group_id in block:
            group = groups[group_id]
            if indices and len(indices) + len(group) > batch_size:
                batches.append((indices, lengths))
                indices, lengths = [], []
            indices.extend(group)
            lengths.append(len(group))
        if indices:
            batches.append((indices, lengths))
    return batches


def grouped_loss(logits, labels, lengths):
    import torch
    from torch.nn.utils.rnn import pad_sequence

    scores = pad_sequence(logits.split(lengths), batch_first=True, padding_value=-torch.inf)
    expected = pad_sequence(labels.split(lengths), batch_first=True).bool()
    no_price = ~expected.any(dim=1, keepdim=True)
    scores = torch.cat((scores, torch.zeros_like(scores[:, :1])), dim=1)
    expected = torch.cat((expected, no_price), dim=1)
    numerator = scores.masked_fill(~expected, -torch.inf).logsumexp(dim=1)
    return (scores.logsumexp(dim=1) - numerator).mean()


def grouped_scores(data, logits, groups):
    probability = np.empty_like(logits)
    for group in groups:
        values = logits[group].astype(np.float64)
        shift = max(0, values.max())
        weights = np.exp(values - shift)
        total = weights.sum() + np.exp(-shift)
        by_surface = {}
        for idx, weight in zip(group, weights):
            text = data[idx].text
            by_surface[text] = by_surface.get(text, 0) + weight
        probability[group] = [by_surface[data[idx].text] / total for idx in group]
    return probability
