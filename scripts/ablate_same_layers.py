"""Is the outlier-masking gain just a different layer choice?

For every direction, evaluate plain and masked rotations on the test set at BOTH layer settings
(the one the plain search picked and the one the masked search picked). Reads runs/*.json.

Usage:  uv run python scripts/ablate_same_layers.py
Output: runs/ablation_same_layers.json
"""

from __future__ import annotations

import json
from pathlib import Path

from platogym.keys import facts_by_id
from platogym.swap import Recipient, apply_map, fit_rotation, load_keys, make_pairs

HF = {
    "Qwen2.5-1.5B": "Qwen/Qwen2.5-1.5B",
    "granite-3.1-2b-base": "ibm-granite/granite-3.1-2b-base",
    "Qwen2.5-7B": "Qwen/Qwen2.5-7B",
    "Mistral-7B-v0.1": "mistralai/Mistral-7B-v0.1",
}


def main() -> None:
    facts = facts_by_id()
    runs = {}
    for p in Path("runs").glob("*__to__*.json"):
        d = json.loads(p.read_text())
        runs[(d["donor"], d["recipient"], d["outliers"]["ratio"])] = d
    directions = sorted({(a, b) for a, b, _ in runs})
    results = []
    for recipient in sorted({b for _, b in directions}):
        rec = Recipient(HF[recipient])
        for donor, _ in [d for d in directions if d[1] == recipient]:
            plain, masked = runs[(donor, recipient, 0.0)], runs[(donor, recipient, 20.0)]
            split_name = plain["split"]
            split = json.loads(Path(f"data/splits/{split_name}.json").read_text())
            rowA, KA = load_keys(donor, split_name)
            rowB, KB = load_keys(recipient, split_name)
            tr, test = split["train"], make_pairs(split["test"], facts, 1)
            xs = [x for x, _ in test]
            for layer_src, run in [("plain-search layers", plain), ("masked-search layers", masked)]:
                la, lb = run["layers"]["donor"], run["layers"]["recipient"]
                ZA, ZB = KA[[rowA[i] for i in tr], la], KB[[rowB[i] for i in tr], lb]
                row = {"donor": donor, "recipient": recipient, "layers_from": layer_src, "la": la, "lb": lb,
                       "n_test": len(test)}
                for name, ratio in [("plain", 0.0), ("masked", 20.0)]:
                    m = fit_rotation(ZA, ZB, ratio)
                    row[name] = rec.accuracy(test, apply_map(m, KA[[rowA[x] for x in xs], la], "mean"), lb, facts)
                print(f"{donor:>20s} -> {recipient:<20s} {layer_src:22s} L{la}->L{lb}: "
                      f"plain {row['plain']:.3f}  masked {row['masked']:.3f}", flush=True)
                results.append(row)
        del rec
    Path("runs/ablation_same_layers.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
