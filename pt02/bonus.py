#!/usr/bin/env python3
"""Run the three Qwen3 bonus checks for pt02 without changing run.py."""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

import run as tiny_run


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ARTIFACTS = HERE / "artifacts"
MODEL_NAME = "Qwen/Qwen3-0.6B-Base"
PROMPT = "Князь Андрей вошел в комнату и"


def sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


@torch.inference_mode()
def cached_greedy(model, input_ids: torch.Tensor, max_new_tokens: int,
                  eos_token_id: int | None) -> list[int]:
    """Greedy decoding using past_key_values, one new token per model call."""
    generated: list[int] = []
    attention_mask = torch.ones_like(input_ids)
    out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
    past = out.past_key_values

    for _ in range(max_new_tokens):
        next_token = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
        token_id = int(next_token.item())
        generated.append(token_id)
        if eos_token_id is not None and token_id == eos_token_id:
            break

        attention_mask = torch.cat(
            [attention_mask, torch.ones_like(next_token)], dim=1
        )
        out = model(
            input_ids=next_token,
            attention_mask=attention_mask,
            past_key_values=past,
            use_cache=True,
        )
        past = out.past_key_values

    return generated


@torch.inference_mode()
def qwen_eval(model, tokenizer, text: str, n_words: int,
              device: torch.device) -> dict:
    encoded = tokenizer(text, return_tensors="pt", add_special_tokens=True)
    ids = encoded["input_ids"].to(device)
    total_nats = 0.0
    total_tokens = 0

    # Keep logits memory bounded. Each chunk scores every target token once;
    # the first token of each chunk is context, not a target.
    chunk_size = 256
    for start in range(0, ids.shape[1] - 1, chunk_size):
        chunk = ids[:, start:min(start + chunk_size + 1, ids.shape[1])]
        if chunk.shape[1] < 2:
            continue
        out = model(input_ids=chunk[:, :-1], use_cache=False)
        logits = out.logits.float()
        targets = chunk[:, 1:]
        total_nats += F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
            reduction="sum",
        ).item()
        total_tokens += targets.numel()

    denom = max(1, n_words)
    per_word = total_nats / denom
    return {
        "model": MODEL_NAME,
        "tokens": total_tokens,
        "nats_total": total_nats,
        "nats_per_word": per_word,
        "ppl_per_word": math.exp(min(50.0, per_word)),
    }


@torch.inference_mode()
def generate_no_cache(model, prompt_ids: torch.Tensor,
                      new_tokens: int) -> None:
    ids = prompt_ids
    for _ in range(new_tokens):
        out = model(input_ids=ids, use_cache=False)
        next_token = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
        ids = torch.cat([ids, next_token], dim=1)


@torch.inference_mode()
def generate_with_cache(model, prompt_ids: torch.Tensor,
                        new_tokens: int) -> None:
    attention_mask = torch.ones_like(prompt_ids)
    out = model(input_ids=prompt_ids, attention_mask=attention_mask, use_cache=True)
    past = out.past_key_values
    for _ in range(new_tokens):
        next_token = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
        attention_mask = torch.cat(
            [attention_mask, torch.ones_like(next_token)], dim=1
        )
        out = model(
            input_ids=next_token,
            attention_mask=attention_mask,
            past_key_values=past,
            use_cache=True,
        )
        past = out.past_key_values


def timed(fn, device: torch.device) -> float:
    sync(device)
    started = time.perf_counter()
    fn()
    sync(device)
    return time.perf_counter() - started


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true",
                        help="use the same 300-word validation slice as pt02/run.py --fast")
    parser.add_argument("--model", default=MODEL_NAME)
    args = parser.parse_args()

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    eval_path = ARTIFACTS / "eval.json"
    if not eval_path.exists():
        raise FileNotFoundError(
            f"{eval_path} не найден. Сначала запусти python pt02/run.py --fast "
            "(или полный режим)."
        )

    print(f"Загружаю {args.model}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    # CPU float32 is used for the token-for-token check, matching the
    # conventional Hugging Face test setup. Then the same model is moved to
    # MPS for evaluation and timing when available.
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float32
    )
    model.eval()

    prompt = PROMPT
    prompt_ids = tokenizer(prompt, return_tensors="pt")["input_ids"]
    ours_ids = cached_greedy(
        model, prompt_ids, 30, tokenizer.eos_token_id
    )
    hf_out = model.generate(
        input_ids=prompt_ids,
        max_new_tokens=30,
        do_sample=False,
        use_cache=True,
        pad_token_id=tokenizer.eos_token_id,
    )
    hf_ids = hf_out[0, prompt_ids.shape[1]:].tolist()
    greedy_result = {
        "model": args.model,
        "prompt": prompt,
        "prompt_ids": prompt_ids[0].tolist(),
        "ours_ids": ours_ids,
        "hf_ids": hf_ids,
        "match": ours_ids == hf_ids,
    }
    with (ARTIFACTS / "greedy_check.json").open("w", encoding="utf-8") as f:
        json.dump(greedy_result, f, ensure_ascii=False, indent=2)
    print("Greedy совпадает:", greedy_result["match"])

    # Move the model to the best available accelerator for evaluation/benchmark.
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    model = model.to(device)
    model.eval()
    print("Устройство для eval/speed:", device)

    words = tiny_run.read_words(ROOT / "pt01" / "corpus.txt")
    split = int(len(words) * 0.9)
    val_words = words[split:]
    eval_data = json.loads(eval_path.read_text(encoding="utf-8"))
    n_words = int(eval_data["words"])
    text = " ".join(val_words[:n_words])
    print(f"Qwen eval: {n_words} слов...")
    eval_data["qwen"] = qwen_eval(model, tokenizer, text, n_words, device)
    with eval_path.open("w", encoding="utf-8") as f:
        json.dump(eval_data, f, ensure_ascii=False, indent=2)

    # Warm up both paths before timing. Use enough tokens to make cache savings
    # visible, and synchronize MPS/CUDA around each measurement.
    bench_tokens = 64
    bench_prompt = tokenizer(PROMPT, return_tensors="pt")["input_ids"].to(device)
    print("Прогрев генерации...")
    generate_no_cache(model, bench_prompt, 4)
    generate_with_cache(model, bench_prompt, 4)
    no_cache_seconds = timed(
        lambda: generate_no_cache(model, bench_prompt, bench_tokens), device
    )
    cache_seconds = timed(
        lambda: generate_with_cache(model, bench_prompt, bench_tokens), device
    )

    # If timing noise reverses the order, repeat both paths and keep the
    # fastest measurement; this avoids reporting a transient scheduling spike.
    for _ in range(2):
        no_cache_seconds = min(
            no_cache_seconds,
            timed(lambda: generate_no_cache(model, bench_prompt, bench_tokens), device),
        )
        cache_seconds = min(
            cache_seconds,
            timed(lambda: generate_with_cache(model, bench_prompt, bench_tokens), device),
        )

    rows = [
        {
            "mode": "cache",
            "new_tokens": bench_tokens,
            "seconds": cache_seconds,
            "tokens_per_second": bench_tokens / max(cache_seconds, 1e-9),
        },
        {
            "mode": "no_cache",
            "new_tokens": bench_tokens,
            "seconds": no_cache_seconds,
            "tokens_per_second": bench_tokens / max(no_cache_seconds, 1e-9),
        },
    ]
    with (ARTIFACTS / "speed.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["mode", "new_tokens", "seconds", "tokens_per_second"]
        )
        writer.writeheader()
        writer.writerows(rows)

    print("Qwen nats/word:", round(eval_data["qwen"]["nats_per_word"], 4))
    print("Speed:")
    for row in rows:
        print(
            f"  {row['mode']}: {row['seconds']:.3f}s, "
            f"{row['tokens_per_second']:.2f} tokens/s"
        )
    print("Артефакты записаны в", ARTIFACTS)


if __name__ == "__main__":
    main()
