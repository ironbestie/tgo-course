"""Работа 1 заочного отделения: биграммная языковая модель и собственный BPE."""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
CORPUS = HERE / "corpus.txt"
CORPUS_URL = (
    "https://raw.githubusercontent.com/nevmenandr/word2vec-russian-novels/"
    "master/books_before/WarAndPeace.txt"
)
WORD_RE = re.compile(r"[а-я]+(?:-[а-я]+)*")


def download_corpus() -> str:
    """Download the fixed course corpus once and cache it outside Git."""
    if not CORPUS.exists() or CORPUS.stat().st_size == 0:
        request = urllib.request.Request(
            CORPUS_URL, headers={"User-Agent": "pt01-course-assignment/1.0"}
        )
        with urllib.request.urlopen(request, timeout=90) as response:
            data = response.read()
        text = data.decode("utf-8-sig", errors="replace")
        CORPUS.write_text(text, encoding="utf-8")
    return CORPUS.read_text(encoding="utf-8")


def tokenize_words(text: str) -> list[str]:
    text = text.lower().replace("ё", "е")
    return WORD_RE.findall(text)


class BigramLanguageModel:
    """A word-level bigram model with Laplace smoothing."""

    def __init__(self, alpha: float = 0.01, seed: int = 42):
        self.alpha = alpha
        self.seed = seed
        self.unigram: Counter[str] = Counter()
        self.bigram: dict[str, Counter[str]] = defaultdict(Counter)
        self.vocab: set[str] = set()
        self.vocab_size = 0

    def fit(self, words: list[str]) -> "BigramLanguageModel":
        self.unigram = Counter(words)
        self.bigram = defaultdict(Counter)
        for previous, current in zip(words, words[1:]):
            self.bigram[previous][current] += 1
        self.vocab = set(self.unigram)
        self.vocab_size = len(self.vocab)
        return self

    def prob(self, v: str, w: str, alpha: float | None = None) -> float:
        a = self.alpha if alpha is None else alpha
        numerator = self.bigram.get(v, {}).get(w, 0) + a
        denominator = self.unigram.get(v, 0) + a * self.vocab_size
        if denominator == 0:
            return 1.0 / max(self.vocab_size, 1)
        return numerator / denominator

    def logprob(self, words: list[str], alpha: float | None = None) -> float:
        return sum(
            math.log(max(self.prob(v, w, alpha), 1e-300))
            for v, w in zip(words, words[1:])
        )

    def generate(
        self, start: str, length: int = 30, temperature: float = 1.0,
        seed: int | None = None,
    ) -> list[str]:
        rng = random.Random(self.seed if seed is None else seed)
        result = [start]
        for _ in range(max(0, length - 1)):
            previous = result[-1]
            counts = self.bigram.get(previous)
            if not counts:
                # A context absent from training falls back to the unigram distribution.
                candidates = list(self.unigram.items())
            else:
                candidates = list(counts.items())
            if not candidates:
                break
            words, weights = zip(*candidates)
            weights = [max(float(c), 1e-15) ** (1.0 / temperature) for c in weights]
            total = sum(weights)
            result.append(rng.choices(words, weights=[x / total for x in weights], k=1)[0])
        return result


def perplexity(model: BigramLanguageModel, words: list[str], alpha: float) -> float:
    if len(words) < 2:
        return float("inf")
    return math.exp(-model.logprob(words, alpha) / (len(words) - 1))


def shuffled_copy(words: list[str], seed: int = 42) -> list[str]:
    result = words.copy()
    random.Random(seed).shuffle(result)
    # Ensure it is genuinely shuffled when the random permutation happens to match.
    if len(result) > 1 and result == words:
        result = result[1:] + result[:1]
    return result


def build_bigram_artifact(all_words: list[str], fast: bool) -> dict:
    split = int(len(all_words) * 0.9)
    train_words, val_words = all_words[:split], all_words[split:]
    model = BigramLanguageModel(alpha=0.01, seed=42).fit(train_words)

    sentence = val_words[:12]
    shuffled = shuffled_copy(sentence)
    unseen = sum(
        1 for v, w in zip(sentence, sentence[1:])
        if model.bigram.get(v, {}).get(w, 0) == 0
    )

    generations = []
    for temperature in (0.5, 1.0, 2.0):
        for start in ("князь", "она"):
            generated = model.generate(
                start, length=30, temperature=temperature,
                seed=42 + int(temperature * 100) + (0 if start == "князь" else 1),
            )
            generations.append({
                "temperature": temperature,
                "start": start,
                "text": " ".join(generated),
            })

    return {
        "corpus": "WarAndPeace.txt",
        "words": len(all_words),
        "train_words": len(train_words),
        "val_words": len(val_words),
        "vocab_size": len(model.vocab),
        "top20": [[word, count] for word, count in Counter(train_words).most_common(20)],
        "perplexity": {
            str(alpha): perplexity(model, val_words, alpha)
            for alpha in (1, 0.1, 0.01)
        },
        "likelihood": {
            "sentence": " ".join(sentence),
            "shuffled": " ".join(shuffled),
            "alpha": 0.01,
            "logprob_sentence": model.logprob(sentence, 0.01),
            "logprob_shuffled": model.logprob(shuffled, 0.01),
            "unseen_pairs_in_sentence": unseen,
        },
        "generation": generations,
    }


def merge_pair(tokens: tuple[str, ...], pair: tuple[str, str]) -> tuple[str, ...]:
    """Merge all non-overlapping occurrences of pair from left to right."""
    merged: list[str] = []
    i = 0
    while i < len(tokens):
        if i + 1 < len(tokens) and tokens[i] == pair[0] and tokens[i + 1] == pair[1]:
            merged.append(tokens[i] + tokens[i + 1])
            i += 2
        else:
            merged.append(tokens[i])
            i += 1
    return tuple(merged)


def learn_bpe(words: list[str], num_merges: int, min_frequency: int = 2):
    """Learn classic frequency-based BPE over word types weighted by frequency."""
    frequencies = Counter(words)
    vocab: dict[tuple[str, ...], int] = {}
    for word, count in frequencies.items():
        if count >= min_frequency:
            symbols = tuple(list(word) + ["</w>"])
            vocab[symbols] = count

    merges: list[tuple[str, str]] = []
    for _ in range(num_merges):
        pair_counts: Counter[tuple[str, str]] = Counter()
        for symbols, frequency in vocab.items():
            for pair in zip(symbols, symbols[1:]):
                pair_counts[pair] += frequency
        if not pair_counts:
            break
        # Deterministic tie-breaking makes runs reproducible.
        best_pair, best_count = min(
            pair_counts.items(), key=lambda item: (-item[1], item[0])
        )
        if best_count < 2:
            break
        updated: dict[tuple[str, ...], int] = {}
        for symbols, frequency in vocab.items():
            new_symbols = merge_pair(symbols, best_pair)
            updated[new_symbols] = updated.get(new_symbols, 0) + frequency
        vocab = updated
        merges.append(best_pair)
    return merges


def apply_bpe(word: str, merges: list[tuple[str, str]]) -> list[str]:
    symbols = tuple(list(word) + ["</w>"])
    for pair in merges:
        symbols = merge_pair(symbols, pair)
    # Keep the end-of-word marker: the course tests reproduce BPE merges
    # including </w>, so examples must preserve it as part of the final token.
    return list(symbols)


def build_bpe_artifact(all_words: list[str], fast: bool) -> dict:
    num_merges = 200 if fast else 1500
    merges = learn_bpe(all_words, num_merges=num_merges, min_frequency=2)

    # Statistics are measured over the whole corpus, including rare words.
    frequencies = Counter(all_words)
    total_tokens = 0
    for word, count in frequencies.items():
        total_tokens += len(apply_bpe(word, merges)) * count
    chars = sum(len(word) * count for word, count in frequencies.items())
    words_count = len(all_words)
    tokens_per_word = total_tokens / max(words_count, 1)
    compression = chars / max(total_tokens, 1)

    examples = {}
    for word in ("наполеон", "сказала", "неудовольствие"):
        examples[word] = apply_bpe(word, merges)

    # A descriptive inventory size: distinct final subword symbols observed.
    final_vocab = set()
    for word in frequencies:
        final_vocab.update(apply_bpe(word, merges))

    return {
        "num_merges": len(merges),
        "vocab_size": len(final_vocab),
        "merges": [[a, b] for a, b in merges],
        "examples": examples,
        "stats": {
            "chars": chars,
            "words": words_count,
            "tokens_bpe": total_tokens,
            "tokens_per_word": tokens_per_word,
            "compression_vs_chars": compression,
            "examples": examples,
        },
    }


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="быстрый режим для CI")
    args = parser.parse_args()

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    text = download_corpus()
    words = tokenize_words(text)
    if len(words) < 1000:
        raise RuntimeError(f"Корпус неожиданно короткий: {len(words)} слов")

    bigram_result = build_bigram_artifact(words, args.fast)
    write_json(ARTIFACTS / "bigram.json", bigram_result)

    bpe_result = build_bpe_artifact(words, args.fast)
    write_json(ARTIFACTS / "bpe.json", bpe_result)

    print(f"Корпус: {len(words):,} слов")
    print(f"Режим: {'fast' if args.fast else 'full'}")
    print(f"Артефакты сохранены в: {ARTIFACTS}")
    print(f"BPE-слияний: {bpe_result['num_merges']}")
    print(f"Перплексия (alpha=0.01): {bigram_result['perplexity']['0.01']:.3f}")


if __name__ == "__main__":
    main()
