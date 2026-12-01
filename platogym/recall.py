"""Which facts does a model recall on its own? (zero-shot, greedy, with a start token: see start_prefix)

Usage:  uv run python -m platogym.recall --model Qwen/Qwen2.5-1.5B [--limit 500]
Output: data/recall/<model-slug>.jsonl  ({"id", "gen", "correct"} per fact)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from functools import lru_cache
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

FACTS = Path("data/facts.jsonl")


def slug(model: str) -> str:
    return model.split("/")[-1]


def device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


@lru_cache(maxsize=None)
def _prefix(name: str) -> str:
    tok = AutoTokenizer.from_pretrained(name)
    ids = tok("a")["input_ids"]
    if tok.bos_token_id is not None and ids and ids[0] == tok.bos_token_id:
        return ""
    return tok.bos_token or "<|endoftext|>"


def start_prefix(tok) -> str:
    """Text of a start token to prepend, for tokenizers that don't add one themselves (Qwen2.5, Granite).

    Without it, a subject at the very start of the prompt (e.g. "France is located in") sits at position 0,
    which these models use as an attention sink with massive activations (values in the thousands).
    Its key then looks nothing like any other key and dominates the Procrustes fit. Mistral adds <s>.
    """
    if os.environ.get("PLATOGYM_NO_START") == "1":  # reproduce the original (v2) pipeline
        return ""
    return _prefix(tok.name_or_path)


def with_start(tok, prompts: list[str]) -> list[str]:
    p = start_prefix(tok)
    return [p + x for x in prompts]


def load(model: str):
    tok = AutoTokenizer.from_pretrained(model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    m = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16).to(device()).eval()
    return tok, m


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s.lower())).strip()


def is_correct(gen: str, answers: list[str]) -> bool:
    """Any alias (>=3 chars) appears as whole words in the first line of the generation."""
    first = norm(gen.strip().split("\n")[0])
    padded = f" {first} "
    return any(len(a) >= 3 and f" {a} " in padded for a in map(norm, answers))


@torch.no_grad()
def run(model: str, batch_size: int, max_new_tokens: int, limit: int | None) -> Path:
    out = Path("data/recall") / f"{slug(model)}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in out.open()} if out.exists() and limit is None else set()
    facts = [x for x in map(json.loads, FACTS.open()) if x["id"] not in done][:limit]
    if done:
        print(f"{slug(model)}: {len(done)} facts already scored, running {len(facts)} new ones")
    if not facts:
        return out
    tok, m = load(model)
    n_ok, t0 = 0, time.time()
    with out.open("a" if done else "w") as f:
        for i in tqdm(range(0, len(facts), batch_size), desc=slug(model)):
            batch = facts[i : i + batch_size]
            enc = tok(with_start(tok, [x["prompt"] for x in batch]), return_tensors="pt", padding=True).to(m.device)
            gen = m.generate(
                **enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id
            )
            texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
            for x, g in zip(batch, texts):
                ok = is_correct(g, x["answers"])
                n_ok += ok
                f.write(json.dumps({"id": x["id"], "gen": g, "correct": ok}) + "\n")
    print(f"{slug(model)}: recalled {n_ok}/{len(facts)} ({n_ok / len(facts):.1%}) in {time.time() - t0:.0f}s -> {out}")
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--max-new-tokens", type=int, default=10)
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args()
    run(a.model, a.batch_size, a.max_new_tokens, a.limit)


if __name__ == "__main__":
    main()
