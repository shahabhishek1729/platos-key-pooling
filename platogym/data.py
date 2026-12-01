"""Build the fact set from PopQA (hypothesised source: 16 relations, matches the post).

Each fact becomes a zero-shot cloze prompt that contains the subject and ends right
before the answer. We record the subject's character span so each model can locate
the *last subject token* (where the key is read / swapped) under its own tokenizer.

Usage:  uv run python -m platogym.data
Output: data/facts.jsonl
"""

from __future__ import annotations

import json
from pathlib import Path

from datasets import load_dataset

# Cloze templates. "{s}" is the subject; the answer should be the continuation.
TEMPLATES: dict[str, str] = {
    "occupation": "{s}'s occupation is",
    "place of birth": "{s} was born in the city of",
    "genre": "The genre of {s} is",
    "father": "The father of {s} is",
    "mother": "The mother of {s} is",
    "country": "{s} is located in the country of",
    "producer": "{s} was produced by",
    "director": "{s} was directed by",
    "screenwriter": "The screenplay for {s} was written by",
    "composer": "The music for {s} was composed by",
    "author": "{s} is a book written by",
    "capital of": "{s} is the capital of",
    "capital": "The capital of {s} is",
    "color": "The color of {s} is",
    "religion": "{s} follows the religion of",
    "sport": "{s} plays the sport of",
}

OUT = Path("data/facts.jsonl")


def build() -> list[dict]:
    ds = load_dataset("akariasai/PopQA", split="test")
    seen: set[tuple[str, str]] = set()
    facts = []
    for row in ds:
        rel, subj = row["prop"], (row["subj"] or "").strip()
        key = (subj, rel)
        if rel not in TEMPLATES or key in seen or not subj:
            continue
        seen.add(key)  # drop duplicate (subject, relation) pairs: ambiguous answers
        tmpl = TEMPLATES[rel]
        prompt = tmpl.format(s=subj)
        start = tmpl.index("{s}")
        answers = json.loads(row["possible_answers"])
        facts.append(
            {
                "id": row["id"],
                "relation": rel,
                "subject": subj,
                "answer": row["obj"],
                "answers": sorted({a for a in answers + [row["obj"]] if a.strip()}),
                "prompt": prompt,
                "subj_span": [start, start + len(subj)],
                "s_pop": row["s_pop"],
            }
        )
    return facts


LRE_DIR = Path("data/lre")  # data/factual/*.json from github.com/evandez/relations
LRE_ID_OFFSET = 100_000_000  # keeps LRE ids disjoint from PopQA ids


def build_lre() -> list[dict]:
    """LRE factual relations (Hernandez et al. 2023), using each relation's zero-shot template.
    LRE gives a single answer string per fact (no aliases)."""
    facts = []
    for path in sorted(LRE_DIR.glob("*.json")):
        d = json.loads(path.read_text())
        tmpl = d["prompt_templates_zs"][0].replace("{}", "{s}")
        start = tmpl.index("{s}")
        seen = set()
        for smp in d["samples"]:
            subj, obj = smp["subject"].strip(), smp["object"].strip()
            if not subj or not obj or subj in seen:
                continue
            seen.add(subj)
            facts.append(
                {
                    "id": LRE_ID_OFFSET + len(facts),
                    "relation": f"lre/{path.stem}",
                    "subject": subj,
                    "answer": obj,
                    "answers": [obj],
                    "prompt": tmpl.format(s=subj),
                    "subj_span": [start, start + len(subj)],
                    "s_pop": None,
                }
            )
    return facts


def main() -> None:
    facts = [{**x, "source": "popqa"} for x in build()]
    if LRE_DIR.exists():
        facts += [{**x, "source": "lre"} for x in build_lre()]
    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w") as f:
        for x in facts:
            f.write(json.dumps(x) + "\n")
    from collections import Counter

    c = Counter(x["relation"] for x in facts)
    print(f"{len(facts)} facts, {len(c)} relations -> {OUT}")
    for r, n in c.most_common():
        print(f"  {r:15s} {n}")


if __name__ == "__main__":
    main()
