"""Train/val/test split for a set of models: facts ALL of them recall, split by subject.

The post doesn't give ratios; we use 60/20/20 by subject (a subject never crosses splits),
and cap train at 5,000 facts (the post fits on "fewer than 5,000").

Usage:  uv run python -m platogym.splits --models Qwen2.5-1.5B granite-3.1-2b-base [--name NAME]
Output: data/splits/<NAME or a__b__...>.json  ({"train": [ids], "val": [...], "test": [...]})
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path


def recalled(slug: str) -> set[int]:
    return {r["id"] for r in map(json.loads, Path(f"data/recall/{slug}.jsonl").open()) if r["correct"]}


def make(models: list[str], seed: int = 0, ratios=(0.6, 0.2, 0.2), max_train: int = 5000) -> dict:
    facts = {x["id"]: x for x in map(json.loads, Path("data/facts.jsonl").open())}
    rec = {m: recalled(m) for m in models}
    both = sorted(set.intersection(*rec.values()))
    subjects = sorted({facts[i]["subject"] for i in both})
    random.Random(seed).shuffle(subjects)
    n = len(subjects)
    cut1, cut2 = int(ratios[0] * n), int((ratios[0] + ratios[1]) * n)
    which = {s: ("train" if k < cut1 else "val" if k < cut2 else "test") for k, s in enumerate(subjects)}
    split = {"train": [], "val": [], "test": []}
    for i in both:
        split[which[facts[i]["subject"]]].append(i)
    split["train"] = split["train"][:max_train]

    print(" | ".join(f"{m}: {len(r)} recalled" for m, r in rec.items()) + f" | all: {len(both)}")
    print({k: len(v) for k, v in split.items()})
    print("relations (both):", dict(Counter(facts[i]["relation"] for i in both).most_common()))
    return split


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", required=True, help="model slugs (recall files must exist)")
    p.add_argument("--name", help="split name (default: slugs joined by __)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    split = make(args.models, args.seed)
    name = args.name or "__".join(args.models)
    out = Path("data/splits") / f"{name}{f'__s{args.seed}' if args.seed else ''}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(split))
    print("->", out)


if __name__ == "__main__":
    main()
