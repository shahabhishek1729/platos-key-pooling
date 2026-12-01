"""Extract "keys": the residual-stream state at the last subject token, at every layer.

Layer convention: layer L means hidden_states[L] in HF = output of decoder block L-1
(L=0 is the embedding output). We never use the final entry (HF applies the final norm there).

Usage:  uv run python -m platogym.keys --model Qwen/Qwen2.5-1.5B            # every fact the model recalls
        uv run python -m platogym.keys --model Qwen/Qwen2.5-1.5B --split NAME # only the facts in a split
Output: data/keys/<model-slug>__<recalled|split>.pt  {"ids": [...], "keys": float16 [n, L+1, d]}
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from tqdm import tqdm

from platogym.recall import load, slug, start_prefix, with_start


def facts_by_id() -> dict[int, dict]:
    return {x["id"]: x for x in map(json.loads, Path("data/facts.jsonl").open())}


def subject_last_token(tok, prompt: str, span: list[int]) -> int:
    """Index (unpadded) of the last token that overlaps the subject's character span."""
    pre = start_prefix(tok)
    enc = tok(pre + prompt, return_offsets_mapping=True)
    end = span[1] + len(pre)
    return max(i for i, (s, e) in enumerate(enc["offset_mapping"]) if e > s and s < end)


def batch_positions(tok, facts: list[dict]) -> tuple[dict, torch.Tensor]:
    """Left-padded batch encoding + position of the last subject token in each padded row."""
    enc = tok(with_start(tok, [f["prompt"] for f in facts]), return_tensors="pt", padding=True)
    T = enc["input_ids"].shape[1]
    lens = enc["attention_mask"].sum(1)
    idx = torch.tensor([subject_last_token(tok, f["prompt"], f["subj_span"]) for f in facts])
    return enc, (T - lens) + idx


@torch.no_grad()
def extract(model: str, ids: list[int], batch_size: int = 32) -> torch.Tensor:
    facts = facts_by_id()
    tok, m = load(model)
    out = []
    for i in tqdm(range(0, len(ids), batch_size), desc=f"keys {slug(model)}"):
        batch = [facts[j] for j in ids[i : i + batch_size]]
        enc, pos = batch_positions(tok, batch)
        hs = m(**enc.to(m.device), output_hidden_states=True).hidden_states
        rows = torch.arange(len(batch), device=m.device)
        out.append(torch.stack([h[rows, pos.to(m.device)] for h in hs], 1).float().cpu())
    return torch.cat(out).to(torch.float16)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--split", help="default: all facts the model recalls")
    a = p.parse_args()
    if a.split:
        split = json.loads(Path(f"data/splits/{a.split}.json").read_text())
        ids = split["train"] + split["val"] + split["test"]
    else:
        ids = [r["id"] for r in map(json.loads, Path(f"data/recall/{slug(a.model)}.jsonl").open()) if r["correct"]]
    keys = extract(a.model, ids)
    out = Path("data/keys") / f"{slug(a.model)}__{a.split or 'recalled'}.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"ids": ids, "keys": keys}, out)
    print(f"{tuple(keys.shape)} -> {out}")


if __name__ == "__main__":
    main()
