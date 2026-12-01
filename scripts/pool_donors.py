"""Do several donors' keys add up in the shared hub?

For each recipient B and each test swap (donor fact x into recipient prompt y), map the keys for x from the
OTHER three models into the hub, average them there, and decode the average into B:
    h_d = ((z_d - mu_d) / n_d) W_d          (each donor's enc view -> hub)
    h   = mean_d h_d                        (pool)
    z_B = mu_B + n_B * h W_B^T              (hub -> B's dec view)
Averaging shrinks the code (the donors' errors partly cancel, but so does some signal), so "-norm" variants
rescale h to the mean norm of the individual h_d.

Methods (same test swaps as runs/hub/<split>.json, whose single-donor "hub" rows are the baseline):
  pool3-hub, pool3-hub-norm      all three donors pooled in the hub
  pool2-hub-norm:<left-out>      two donors pooled (one per left-out donor)
  pool3-direct-norm              the three direct pairwise maps into B, averaged in B's space and norm-matched
                                 (does pooling need a hub at all?)

Usage:  PYTHONPATH=. uv run python scripts/pool_donors.py [--seed 1]
Output: runs/hub/pool_<split>[__s<seed>].json
"""

import argparse
import json
from pathlib import Path

import torch

from platogym.hub import fit_hub, pairwise_layers, prep
from platogym.keys import facts_by_id
from platogym.models import HF
from platogym.swap import Recipient, fit_rotation, load_keys, make_pairs

MODELS = ["Qwen2.5-1.5B", "granite-3.1-2b-base", "Qwen2.5-7B", "Mistral-7B-v0.1"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="hub4")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    facts = facts_by_id()
    name = f"{a.split}{f'__s{a.seed}' if a.seed else ''}"
    split = json.loads(Path(f"data/splits/{name}.json").read_text())
    tr = split["train"]
    test = make_pairs(split["test"], facts, a.seed + 1)
    xs = [x for x, _ in test]
    layers = pairwise_layers()
    keys = {m: load_keys(m) for m in MODELS}

    def Z(m, layer, ids):
        row, K = keys[m]
        return K[[row[i] for i in ids], layer].float()

    V = {f"{m}@{r}": prep(Z(m, layers[m][r], tr), 0.0) for m in MODELS for r in ("enc", "dec")}
    k = min(v["X"].shape[1] for v in V.values())
    W, _, _ = fit_hub(V, k)

    def to_hub(d):
        v = V[f"{d}@enc"]
        return (Z(d, layers[d]["enc"], xs) - v["mu"])[:, v["keep"]] / v["n"] @ W[f"{d}@enc"]

    def from_hub(h, b):
        v = V[f"{b}@dec"]
        out = v["mu"].expand(len(h), -1).clone()
        out[:, v["keep"]] = v["mu"][v["keep"]] + v["n"] * h @ W[f"{b}@dec"].T
        return out

    def pool(codes, norm_match):
        h = torch.stack(codes).mean(0)
        if norm_match:
            target = torch.stack([c.norm(dim=1) for c in codes]).mean(0)
            h = h * (target / h.norm(dim=1).clamp_min(1e-9))[:, None]
        return h

    out_path = Path("runs/hub") / f"pool_{name}.json"
    rows = json.loads(out_path.read_text())["rows"] if out_path.exists() else []
    seen = {(r["recipient"], r["method"]) for r in rows}
    for b in MODELS:
        donors = [d for d in MODELS if d != b]
        lb = layers[b]["dec"]
        codes = {d: to_hub(d) for d in donors}
        todo = {
            "pool3-hub": lambda: from_hub(pool(list(codes.values()), False), b),
            "pool3-hub-norm": lambda: from_hub(pool(list(codes.values()), True), b),
        }
        for left in donors:
            todo[f"pool2-hub-norm:-{left}"] = (
                lambda left=left: from_hub(pool([codes[d] for d in donors if d != left], True), b))

        def pool_direct():
            mus, outs = None, []
            for d in donors:
                m = fit_rotation(Z(d, layers[d]["enc"], tr), Z(b, lb, tr))
                outs.append(m["s"] * (Z(d, layers[d]["enc"], xs) - m["muA"]) @ m["R"].T)
                mus = m["muB"]
            dev = pool(outs, True)
            return mus + dev

        todo["pool3-direct-norm"] = pool_direct
        todo = {k2: f for k2, f in todo.items() if (b, k2) not in seen}
        if not todo:
            continue
        rec = Recipient(HF[b])
        for meth, make in todo.items():
            hits = rec.outcomes(test, make(), lb, facts)
            rows.append({"recipient": b, "donors": donors, "method": meth, "lb": lb,
                         "acc": sum(hits) / len(hits), "hits": [int(h) for h in hits]})
            print(f"{b:>22s} {meth:40s} {rows[-1]['acc']:.3f}", flush=True)
            out_path.write_text(json.dumps({"split": name, "seed": a.seed, "test_pairs": test, "rows": rows}))
        del rec
    print("->", out_path)


if __name__ == "__main__":
    main()
