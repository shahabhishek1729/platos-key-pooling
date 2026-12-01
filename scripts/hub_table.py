"""Summarize runs/hub/hub4.json as markdown tables.

Usage:  uv run python scripts/hub_table.py
"""

import json
from pathlib import Path
from statistics import median

d = json.loads(Path("runs/hub/hub4.json").read_text())
SHORT = {"Qwen2.5-1.5B": "Qwen-1.5B", "granite-3.1-2b-base": "Granite-2B", "Qwen2.5-7B": "Qwen-7B",
         "Mistral-7B-v0.1": "Mistral-7B"}
acc = {(r["donor"], r["recipient"], r["method"]): r["acc"] for r in d["rows"]}
selfs = {b: acc[(b, b, "self")] for (_, b, m) in acc if m == "self"}
methods = ["direct", "hub", "hub-k256", "hub-heldout:donor", "hub-heldout:recipient", "hub-unmasked", "hub-random"]
dirs = sorted({(a, b) for a, b, m in acc if m != "self"}, key=lambda x: (x[1], x[0]))
pairwise = {("Qwen2.5-1.5B", "granite-3.1-2b-base"), ("granite-3.1-2b-base", "Qwen2.5-1.5B"),
            ("Qwen2.5-7B", "Mistral-7B-v0.1"), ("Mistral-7B-v0.1", "Qwen2.5-7B")}

print(f"train facts {d['n_train']}, test swaps {d['n_test_pairs']}\n")
print("| Donor → Recipient | " + " | ".join(methods) + " | self |")
print("|---" * (len(methods) + 2) + "|")
for a, b in dirs:
    cells = [f"{acc[(a, b, m)]:.1%}" if (a, b, m) in acc else "–" for m in methods]
    tag = "" if (a, b) in pairwise else " *"
    print(f"| {SHORT[a]} → {SHORT[b]}{tag} | " + " | ".join(cells) + f" | {selfs.get(b, float('nan')):.1%} |")

print("\nMedian over directions (transfer, retention = transfer / self):")
for m in methods:
    xs = [(acc[(a, b, m)], acc[(a, b, m)] / selfs[b]) for a, b in dirs if (a, b, m) in acc and b in selfs]
    if xs:
        print(f"  {m:24s} {median(x for x, _ in xs):.1%}  retention {median(r for _, r in xs):.0%}  (n={len(xs)})")
ratios = [acc[(a, b, "hub")] / acc[(a, b, "direct")] for a, b in dirs if (a, b, "hub") in acc]
if ratios:
    print(f"\nhub / direct: median {median(ratios):.2f}, min {min(ratios):.2f}, max {max(ratios):.2f}")
