#!/usr/bin/env python3
"""Train a small decoder-only Transformer on War and Peace using the course BPE."""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
CORPUS_URL = "https://raw.githubusercontent.com/nevmenandr/word2vec-russian-novels/master/books_before/WarAndPeace.txt"
TOKEN_RE = re.compile(r"[а-я]+(?:-[а-я]+)*")
SEED = 0


def read_words(corpus_path: Path) -> list[str]:
    if not corpus_path.exists():
        corpus_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Скачиваю корпус: {CORPUS_URL}")
        urllib.request.urlretrieve(CORPUS_URL, corpus_path)
    text = corpus_path.read_text(encoding="utf-8", errors="ignore").lower().replace("ё", "е")
    return TOKEN_RE.findall(text)


def read_merges(path: Path) -> list[tuple[str, str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    raw = data.get("merges", [])
    result = []
    for item in raw:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            result.append((str(item[0]), str(item[1])))
        elif isinstance(item, dict):
            a = item.get("left", item.get("a", item.get("first")))
            b = item.get("right", item.get("b", item.get("second")))
            if a is not None and b is not None:
                result.append((str(a), str(b)))
        elif isinstance(item, str):
            # Accept common serialized pair formats.
            if "\t" in item:
                a, b = item.split("\t", 1)
            elif " " in item:
                a, b = item.split(" ", 1)
            elif "||" in item:
                a, b = item.split("||", 1)
            else:
                continue
            result.append((a, b))
    if not result:
        raise ValueError(f"Не удалось прочитать список merges из {path}")
    return result


class BPETokenizer:
    def __init__(self, merges: list[tuple[str, str]]):
        self.merges = merges
        self.ranks = {pair: i for i, pair in enumerate(merges)}
        self.cache: dict[str, list[str]] = {}

    def encode_word(self, word: str) -> list[str]:
        if word in self.cache:
            return self.cache[word]
        pieces = list(word) + ["</w>"]
        while len(pieces) > 1:
            candidates = [
                (self.ranks[(pieces[i], pieces[i + 1])], i)
                for i in range(len(pieces) - 1)
                if (pieces[i], pieces[i + 1]) in self.ranks
            ]
            if not candidates:
                break
            _, i = min(candidates)
            pieces[i:i + 2] = [pieces[i] + pieces[i + 1]]
        self.cache[word] = pieces
        return pieces

    def encode_words(self, words: list[str]) -> list[str]:
        out: list[str] = []
        for word in words:
            out.extend(self.encode_word(word))
        return out

    @staticmethod
    def decode(tokens: list[str]) -> str:
        return "".join(tokens).replace("</w>", " ").strip()


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, context: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        mask = torch.tril(torch.ones(context, context, dtype=torch.bool))
        self.register_buffer("mask", mask.view(1, 1, context, context), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~self.mask[:, :, :t, :t], float("-inf"))
        weights = F.softmax(scores, dim=-1)
        y = weights @ v
        y = y.transpose(1, 2).contiguous().view(b, t, c)
        return self.proj(y)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, context: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, context)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x


class TinyTransformer(nn.Module):
    def __init__(self, vocab_size: int, d_model=128, n_layers=4,
                 n_heads=4, d_ff=512, context=128):
        super().__init__()
        self.context = context
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(context, d_model)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, context)
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        _, t = idx.shape
        pos = torch.arange(t, device=idx.device)
        x = self.token_emb(idx) + self.pos_emb(pos)[None, :, :]
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln_f(x))


def batch_windows(data: torch.Tensor, batch: int, context: int, device: torch.device):
    max_start = len(data) - context - 1
    starts = torch.randint(0, max_start + 1, (batch,))
    x = torch.stack([data[int(s):int(s) + context] for s in starts])
    y = torch.stack([data[int(s) + 1:int(s) + context + 1] for s in starts])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, train_data, val_data, context, device, n_batches=5):
    model.eval()
    result = {}
    for name, data in (("train", train_data), ("val", val_data)):
        losses = []
        for _ in range(n_batches):
            x, y = batch_windows(data, min(8, max(1, len(data) // (context + 1))),
                                 context, device)
            logits = model(x)
            losses.append(F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                          y.reshape(-1)).item())
        result[name] = sum(losses) / len(losses)
    model.train()
    return result


@torch.no_grad()
def generate_ids(model, prompt_ids: list[int], max_new_tokens: int,
                 temperature: float, top_p: float | None, device: torch.device):
    model.eval()
    ids = list(prompt_ids)
    for _ in range(max_new_tokens):
        context_ids = ids[-model.context:]
        x = torch.tensor([context_ids], dtype=torch.long, device=device)
        logits = model(x)[0, -1, :]
        if temperature == 0:
            next_id = int(torch.argmax(logits).item())
        else:
            logits = logits / temperature
            probs = F.softmax(logits, dim=-1)
            if top_p is not None:
                sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                cumulative = torch.cumsum(sorted_probs, dim=0)
                remove = cumulative - sorted_probs >= top_p
                sorted_probs[remove] = 0
                filtered = torch.zeros_like(probs).scatter(0, sorted_idx, sorted_probs)
                probs = filtered / filtered.sum()
            next_id = int(torch.multinomial(probs, 1).item())
        ids.append(next_id)
    model.train()
    return ids[len(prompt_ids):]


def first_repeated_quad(ids: list[int]):
    seen = set()
    for i in range(len(ids) - 3):
        quad = tuple(ids[i:i + 4])
        if quad in seen:
            return i
        seen.add(quad)
    return None


def build_bigram_eval(train_words: list[str], val_words: list[str], n_words: int):
    counts = Counter(train_words)
    pairs = Counter(zip(train_words[:-1], train_words[1:]))
    vocab = len(counts)
    words = val_words[:n_words]
    nats = 0.0
    tokens = 0
    for a, b in zip(words[:-1], words[1:]):
        p = (pairs[(a, b)] + 0.01) / (counts[a] + 0.01 * vocab)
        nats -= math.log(max(p, 1e-300))
        tokens += 1
    denom = max(1, len(words))
    return {
        "tokens": tokens,
        "nats_total": nats,
        "nats_per_word": nats / denom,
        "ppl_per_word": math.exp(min(50, nats / denom)),
        "alpha": 0.01,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--bpe", type=str, default=str(HERE.parent / "pt01" / "artifacts" / "bpe.json"))
    parser.add_argument("--corpus", type=str, default=str(HERE.parent / "pt01" / "corpus.txt"))
    args = parser.parse_args()

    random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    started = time.time()
    words = read_words(Path(args.corpus))
    split = int(len(words) * 0.9)
    train_words, val_words = words[:split], words[split:]
    merges = read_merges(Path(args.bpe))
    tokenizer = BPETokenizer(merges)

    train_tokens = tokenizer.encode_words(train_words)
    val_tokens = tokenizer.encode_words(val_words)
    vocab_items = sorted(set(train_tokens) | set(val_tokens))
    stoi = {token: i for i, token in enumerate(vocab_items)}
    itos = vocab_items
    train_ids = torch.tensor([stoi[t] for t in train_tokens], dtype=torch.long)
    val_ids = torch.tensor([stoi[t] for t in val_tokens], dtype=torch.long)

    d_model, n_layers, n_heads, d_ff, context = 128, 4, 4, 512, 128
    steps, batch, interval = (200, 16, 25) if args.fast else (2000, 32, 100)
    lr = 1e-3
    model = TinyTransformer(len(vocab_items), d_model, n_layers, n_heads, d_ff, context).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    artifacts = HERE / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)

    # Fixed validation windows for stable evaluation.
    val_starts = torch.linspace(0, max(0, len(val_ids) - context - 1), 20).long()
    val_x = torch.stack([val_ids[int(s):int(s) + context] for s in val_starts]).to(device)
    val_y = torch.stack([val_ids[int(s) + 1:int(s) + context + 1] for s in val_starts]).to(device)

    @torch.no_grad()
    def fixed_val_loss():
        model.eval()
        logits = model(val_x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), val_y.reshape(-1)).item()
        model.train()
        return loss

    def random_train_loss():
        model.eval()
        x, y = batch_windows(train_ids, batch, context, device)
        with torch.no_grad():
            loss = F.cross_entropy(model(x).reshape(-1, len(vocab_items)), y.reshape(-1)).item()
        model.train()
        return loss

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    curve = []
    train_loss0 = random_train_loss()
    val_loss0 = fixed_val_loss()
    curve.append((0, train_loss0, val_loss0))
    print(f"Устройство: {device}; словарь: {len(vocab_items)}; параметров: {n_params:,}")
    print(f"Обучающих токенов: {len(train_ids):,}; валидационных: {len(val_ids):,}")
    print(f"Шагов: {steps}; batch: {batch}")

    prompt = "князь андрей"
    prompt_ids = [stoi[t] for t in tokenizer.encode_words(TOKEN_RE.findall(prompt))]
    initial_ids = generate_ids(model, prompt_ids, 60, 0.8, None, device)
    samples = [{"step": 0, "text": prompt + " " + tokenizer.decode([itos[i] for i in initial_ids])}]
    interval_train_losses = []
    sample_steps = {50, 100, steps} if args.fast else {100, 500, steps}

    for step in range(1, steps + 1):
        x, y = batch_windows(train_ids, batch, context, device)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, len(vocab_items)), y.reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        interval_train_losses.append(loss.item())

        if step % interval == 0 or step == steps:
            train_avg = sum(interval_train_losses) / len(interval_train_losses)
            val_avg = fixed_val_loss()
            curve.append((step, train_avg, val_avg))
            interval_train_losses = []
            print(f"step {step:4d}/{steps}: train={train_avg:.4f}, val={val_avg:.4f}")

        if step in sample_steps:
            new_ids = generate_ids(model, prompt_ids, 60, 0.8, None, device)
            samples.append({"step": step, "text": prompt + " " + tokenizer.decode([itos[i] for i in new_ids])})

    # Ensure exactly the required four checkpoints (step 0, intermediate, last).
    required = [0, 50, 100, steps] if args.fast else [0, 100, 500, steps]
    by_step = {item["step"]: item for item in samples}
    samples = [by_step[s] for s in required if s in by_step]
    if len(samples) < 4:
        for s in required:
            if s not in by_step:
                new_ids = generate_ids(model, prompt_ids, 60, 0.8, None, device)
                by_step[s] = {"step": s, "text": prompt + " " + tokenizer.decode([itos[i] for i in new_ids])}
        samples = [by_step[s] for s in required]

    # Generation modes.
    max_new = 40 if args.fast else 80
    modes = [
        ("greedy", 0.0, None),
        ("t0.7", 0.7, None),
        ("t1.5", 1.5, None),
        ("top_p0.9", 1.0, 0.9),
    ]
    runs = []
    for name, temp, top_p in modes:
        ids = generate_ids(model, prompt_ids, max_new, temp, top_p, device)
        run = {
            "name": name, "temperature": temp, "top_p": top_p,
            "text": tokenizer.decode([itos[i] for i in ids]),
            "ids": ids, "n_tokens": len(ids),
        }
        if name == "greedy":
            run["loop_start"] = first_repeated_quad(ids)
        runs.append(run)

    # Evaluation on held-out words. The Transformer is evaluated over the BPE stream.
    eval_words = 300 if args.fast else 2000
    eval_word_list = val_words[:eval_words]
    eval_token_list = tokenizer.encode_words(eval_word_list)
    eval_ids = torch.tensor([stoi[t] for t in eval_token_list], dtype=torch.long)
    model.eval()
    tiny_nats = 0.0
    tiny_tokens = 0
    with torch.no_grad():
        for start in range(0, len(eval_ids) - 1, context):
            chunk = eval_ids[start:start + context + 1]
            if len(chunk) < 2:
                continue
            x = chunk[:-1].unsqueeze(0).to(device)
            y = chunk[1:].to(device)
            logits = model(x)[0]
            tiny_nats += F.cross_entropy(logits, y, reduction="sum").item()
            tiny_tokens += len(y)
    tiny = {
        "tokens": tiny_tokens,
        "nats_total": tiny_nats,
        "nats_per_word": tiny_nats / max(1, len(eval_word_list)),
        "ppl_per_word": math.exp(min(50, tiny_nats / max(1, len(eval_word_list)))),
    }
    bigram = build_bigram_eval(train_words, val_words, len(eval_word_list))

    elapsed = (time.time() - started) / 60.0
    config = {
        "vocab_size": len(vocab_items), "d_model": d_model, "n_layers": n_layers,
        "n_heads": n_heads, "d_ff": d_ff, "context": context, "n_params": n_params,
        "steps": steps, "batch": batch, "lr": lr, "seed": SEED,
        "train_tokens": len(train_ids), "val_tokens": len(val_ids),
        "bpe_merges": len(merges), "train_minutes": round(elapsed, 3),
        "device": str(device),
    }
    with (artifacts / "tiny_config.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    with (artifacts / "train_curve.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "train_loss", "val_loss"])
        writer.writerows([[s, f"{tr:.6f}", f"{va:.6f}"] for s, tr, va in curve])
    with (artifacts / "samples.json").open("w", encoding="utf-8") as f:
        json.dump({"prompt": prompt, "temperature": 0.8, "samples": samples}, f, ensure_ascii=False, indent=2)
    with (artifacts / "generation.json").open("w", encoding="utf-8") as f:
        json.dump({"model": "tiny", "prompt": prompt, "max_new_tokens": max_new, "runs": runs}, f, ensure_ascii=False, indent=2)
    with (artifacts / "eval.json").open("w", encoding="utf-8") as f:
        json.dump({"words": len(eval_word_list), "bigram": bigram, "tiny": tiny}, f, ensure_ascii=False, indent=2)

    print(f"\nГотово за {elapsed:.2f} мин.")
    print("Артефакты:", artifacts)
    print("Eval nats/word: bigram={:.4f}, tiny={:.4f}".format(
        bigram["nats_per_word"], tiny["nats_per_word"]))


if __name__ == "__main__":
    main()
