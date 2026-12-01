"""Can we pick the swap layers WITHOUT running any swaps?

The post shows that the layers where two models look most alike (mutual-kNN similarity) transfer almost nothing,
so it picks layers by running swaps on validation (an expensive generation sweep over a layer grid). Here every
cell (donor layer la, recipient layer lb) of that grid gets cheap scores computed from keys and weights only,
and we ask which score tracks the measured validation transfer.

Scores per cell, on the validation facts (each mapped donor key q_x is a query; candidates = validation facts of
the same relation, keys taken from the recipient at lb):
  hebbian_top1    fraction of facts whose mapped key retrieves the RIGHT ANSWER in the recipient MLP's feature
                  space: the nearest key (cosine of phi) belongs to x or to a same-relation fact with x's answer,
                  phi(h) = act(gate(n(h))) * up(n(h)) for the MLP of block lb
                  ("MLPs are Hebbian Memories": retrieval = kernel match in that feature space)
  hebbian_margin  mean of cos_phi(q_x, k_x) - max_{j != x} cos_phi(q_x, k_j)
  key_top1        the same retrieval with plain cosine on centered keys (no MLP)
  fit_r2          Procrustes fit quality on train: 1 - ||B - s A R^T||^2 / ||B||^2 (centered)
  mknn            mutual k-NN overlap of donor keys at la and recipient keys at lb (k=10), the similarity metric
                  the post shows picks bad layers
For each direction: Spearman correlation with measured validation transfer across the grid, and the measured
transfer at the cell each score would pick (vs the best cell).

Usage:  uv run python scripts/predict_layers.py
Output: runs/predict_layers.json
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from platogym.keys import facts_by_id
from platogym.models import HF
from platogym.recall import load, norm
from platogym.swap import fit_rotation, apply_map, load_keys


def ranks(x):
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    for v in np.unique(x):  # average ties
        r[x == v] = r[x == v].mean()
    return r


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def mknn(A, B, k=10):
    def nn(X):
        X = F.normalize(X - X.mean(0), dim=1)
        S = X @ X.T
        S.fill_diagonal_(-2)
        return S.topk(k, dim=1).indices
    na, nb = nn(A), nn(B)
    return float(np.mean([len(set(na[i].tolist()) & set(nb[i].tolist())) / k for i in range(len(A))]))


@torch.no_grad()
def main() -> None:
    facts = facts_by_id()
    out = []
    runs = [json.loads(p.read_text()) for p in sorted(Path("runs").glob("*__to__*.json"))
            if "__s" not in p.stem and "__outl" not in p.stem]
    for run in runs:
        a, b = run["donor"], run["recipient"]
        split = json.loads(Path(f"data/splits/{run['split']}.json").read_text())
        tr, val = split["train"], sorted(split["val"])
        rowA, KA = load_keys(a)
        rowB, KB = load_keys(b)
        Z = lambda K, row, ids, l: K[[row[i] for i in ids], l].float()  # noqa: E731
        by_rel = defaultdict(list)
        for k, x in enumerate(val):
            by_rel[facts[x]["relation"]].append(k)
        alias = [{norm(t) for t in facts[x]["answers"]} for x in val]
        same = [[j for j in by_rel[facts[x]["relation"]] if j != k] for k, x in enumerate(val)]
        comp = [[j for j in same[k] if not (alias[k] & alias[j])] for k in range(len(val))]  # different answer
        right = [[k] + [j for j in same[k] if alias[k] & alias[j]] for k in range(len(val))]  # same answer
        keep = [k for k in range(len(val)) if comp[k]]
        grid = {tuple(map(int, c.split(","))): v for c, v in run["val_grid"].items()}
        _, model = load(HF[b])
        layers = model.model.layers
        dev, dt = next(model.parameters()).device, next(model.parameters()).dtype

        def phi(X, lb):
            blk = layers[lb]
            h = blk.post_attention_layernorm(X.to(dev, dt))
            return (blk.mlp.act_fn(blk.mlp.gate_proj(h)) * blk.mlp.up_proj(h)).float().cpu()

        def retrieval(Q, K):
            """top-1 and margin: query k should match candidate k among same-relation candidates."""
            S = F.normalize(Q, dim=1) @ F.normalize(K, dim=1).T
            top, marg = [], []
            for k in keep:
                c, r = S[k, comp[k]].max(), S[k, right[k]].max()
                top.append(float(r > c))
                marg.append(float(r - c))
            return float(np.mean(top)), float(np.mean(marg))

        cache = {}
        rows = []
        for (la, lb), acc in sorted(grid.items()):
            m = fit_rotation(Z(KA, rowA, tr, la), Z(KB, rowB, tr, lb))
            A_tr, B_tr = Z(KA, rowA, tr, la), Z(KB, rowB, tr, lb)
            At, Bt = A_tr - m["muA"], B_tr - m["muB"]
            r2 = 1 - float((Bt - m["s"] * At @ m["R"].T).pow(2).sum() / Bt.pow(2).sum())
            Q = apply_map(m, Z(KA, rowA, val, la), "mean")
            Kv = Z(KB, rowB, val, lb)
            if lb not in cache:
                cache[lb] = phi(Kv, lb)
            h_top, h_marg = retrieval(phi(Q, lb), cache[lb])
            k_top, _ = retrieval(Q - m["muB"], Kv - m["muB"])
            if (la, lb, "mknn") not in cache:
                cache[(la, lb, "mknn")] = mknn(Z(KA, rowA, val, la), Kv)
            rows.append({"la": la, "lb": lb, "val_transfer": acc, "hebbian_top1": h_top, "hebbian_margin": h_marg,
                         "key_top1": k_top, "fit_r2": r2, "mknn": cache[(la, lb, "mknn")]})
        del model
        best = max(r["val_transfer"] for r in rows)
        summary = {"donor": a, "recipient": b, "n_cells": len(rows), "best_val_transfer": best, "scores": {}}
        for s in ["hebbian_top1", "hebbian_margin", "key_top1", "fit_r2", "mknn"]:
            pick = max(rows, key=lambda r: r[s])
            summary["scores"][s] = {"spearman": spearman([r[s] for r in rows], [r["val_transfer"] for r in rows]),
                                    "picked": [pick["la"], pick["lb"]], "picked_val_transfer": pick["val_transfer"]}
        print(json.dumps(summary), flush=True)
        out.append({**summary, "cells": rows})
    Path("runs/predict_layers.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
