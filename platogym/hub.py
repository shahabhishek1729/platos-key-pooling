"""One shared "hub" space for all models (generalized Procrustes), instead of one map per pair.

Each view v = (model, layer) gives centered, unit-Frobenius-norm train keys X_v (n x d_v).
We fit semi-orthogonal maps W_v (d_v x k, W_v^T W_v = I) and a hub H (n x k) to minimize
    sum_v || X_v W_v - H ||_F^2
by alternating H = mean_v X_v W_v and W_v = polar(X_v^T H), starting from the top-k PCA of [X_1 ... X_V].

A swap from donor A into recipient B goes through the hub:
    z_B_hat = mu_B + (n_B / n_A) * (z_A - mu_A) W_A W_B^T
i.e. the pairwise map with R = W_B W_A^T. N models need N maps instead of N(N-1).

Each model contributes two views: its key at its donor ("enc") layer and at its recipient ("dec") layer.
A direction A -> B reads A's enc view and writes B's dec view.

Methods, all on the same test swaps:
  direct                 pairwise Procrustes fit on the same train facts (the post's map)
  hub                    all models fit jointly, k = largest common dim
  hub-k256               same, k = 256
  hub-heldout:donor      hub fit WITHOUT the donor; the donor is then attached with one Procrustes fit to
  hub-heldout:recipient  the hub coordinates (same for the recipient), so it is never fit against its partner
  hub-random             hub map with R replaced by a random semi-orthogonal matrix (control)
  self                   recipient's own key (ceiling)

Usage:  uv run python -m platogym.hub --split hub4 [--seed 1] [--models slug ...] [--layers runs/layers.json]
Output: runs/hub/<split>[__s<seed>].json (rows cached: a rerun only evaluates what is missing)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from platogym.keys import facts_by_id
from platogym.models import HF
from platogym.swap import Recipient, apply_map, fit_rotation, load_keys, make_pairs, outlier_dims, random_rotation

METHODS = ["direct", "hub", "hub-k256", "hub-heldout:donor", "hub-heldout:recipient", "hub-random"]


def pairwise_layers() -> dict[str, dict[str, int]]:
    """enc = layer the model was read at as a donor, dec = layer it was written at as a recipient
    (from the seed-0 pairwise runs with layer search)."""
    L = {}
    for p in Path("runs").glob("*__to__*.json"):
        if "__s" in p.stem or "__outl" in p.stem:
            continue
        d = json.loads(p.read_text())
        L.setdefault(d["donor"], {})["enc"] = d["layers"]["donor"]
        L.setdefault(d["recipient"], {})["dec"] = d["layers"]["recipient"]
    return L


def prep(Z: torch.Tensor, ratio: float) -> dict:
    keep = ~outlier_dims(Z, ratio)
    mu = Z.mean(0)
    X = (Z - mu)[:, keep]
    n = X.norm()
    return {"mu": mu, "keep": keep, "n": n, "X": X / n}


def polar(M: torch.Tensor) -> torch.Tensor:
    U, _, Vh = torch.linalg.svd(M, full_matrices=False)
    return U @ Vh


def fit_hub(views: dict[str, dict], k: int, iters: int = 200, tol: float = 1e-7) -> tuple[dict, torch.Tensor, list]:
    """Generalized Procrustes with semi-orthogonal maps into a k-dim hub. Returns ({view: W}, H, loss curve)."""
    names = list(views)
    U, S, _ = torch.linalg.svd(torch.cat([views[v]["X"] for v in names], 1), full_matrices=False)
    H = U[:, :k] * S[:k] / len(names)
    losses, W = [], {}
    for _ in range(iters):
        W = {v: polar(views[v]["X"].T @ H) for v in names}
        P = {v: views[v]["X"] @ W[v] for v in names}
        H = torch.stack(list(P.values())).mean(0)
        losses.append(sum(float((P[v] - H).pow(2).sum()) for v in names))
        if len(losses) > 1 and losses[-2] - losses[-1] < tol * losses[-2]:
            break
    return W, H, losses


def attach(view: dict, H: torch.Tensor) -> torch.Tensor:
    """Add a new model to an existing hub: one Procrustes fit of its keys to the hub coordinates."""
    return polar(view["X"].T @ H)


def hub_map(views: dict, W: dict, a: str, b: str) -> dict:
    """Pairwise map A -> B composed through the hub, in the format apply_map expects."""
    A, B = views[a], views[b]
    return {"muA": A["mu"], "muB": B["mu"], "R": W[b] @ W[a].T, "s": B["n"] / A["n"],
            "keepA": A["keep"], "keepB": B["keep"]}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="hub4")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--models", nargs="+", default=["Qwen2.5-1.5B", "granite-3.1-2b-base", "Qwen2.5-7B",
                                                   "Mistral-7B-v0.1"])
    p.add_argument("--layers", help="json {slug: {enc, dec}}; default: from the pairwise runs")
    p.add_argument("--ratio", type=float, default=0.0, help="outlier masking (0 = off)")
    p.add_argument("--methods", nargs="+", default=METHODS)
    a = p.parse_args()

    facts = facts_by_id()
    split_file = f"{a.split}{f'__s{a.seed}' if a.seed else ''}"
    split = json.loads(Path(f"data/splits/{split_file}.json").read_text())
    tr = split["train"]
    test = make_pairs(split["test"], facts, a.seed + 1)
    xs = [x for x, _ in test]
    layers = json.loads(Path(a.layers).read_text()) if a.layers else pairwise_layers()
    models = a.models
    keys = {m: load_keys(m) for m in models}
    out_path = Path("runs/hub") / f"{split_file}.json"

    def Z(m, layer, ids):
        row, K = keys[m]
        return K[[row[i] for i in ids], layer].float()

    def vname(m, role):
        return f"{m}@{role}"

    # ---- fit hubs
    V = {vname(m, r): prep(Z(m, layers[m][r], tr), a.ratio) for m in models for r in ("enc", "dec")}
    kmax = min(v["X"].shape[1] for v in V.values())
    info = {"views": {v: {"dims_masked": int((~V[v]["keep"]).sum())} for v in V}}
    hubs = {}
    for name, k in [("hub", kmax), ("hub-k256", 256)]:
        W, H, losses = fit_hub(V, k)
        hubs[name] = W
        info[name] = {"k": k, "iters": len(losses)}
        if name == "hub":
            for v in V:
                cos = torch.nn.functional.cosine_similarity(V[v]["X"] @ W[v], H, dim=1).mean()
                info["views"][v]["train_cos_to_hub"] = float(cos)
    heldout = {}
    for m in models:
        Vr = {v: V[v] for v in V if not v.startswith(m + "@")}
        Wr, H, _ = fit_hub(Vr, kmax)
        for r in ("enc", "dec"):
            Wr[vname(m, r)] = attach(V[vname(m, r)], H)
        heldout[m] = Wr
    print(json.dumps(info, indent=1), flush=True)

    # ---- evaluate
    rows = json.loads(out_path.read_text())["rows"] if out_path.exists() else []
    seen = {(r["donor"], r["recipient"], r["method"]) for r in rows}

    def save():
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"split": split_file, "seed": a.seed, "models": models, "ratio": a.ratio,
                                        "n_train": len(tr), "test_pairs": test, "layers": layers, "fit": info,
                                        "rows": rows}))

    for b in models:
        lb = layers[b]["dec"]
        todo = [(d, meth) for d in models if d != b for meth in a.methods if (d, b, meth) not in seen]
        if (b, b, "self") not in seen:
            todo.append((b, "self"))
        if not todo:
            continue
        rec = Recipient(HF[b])
        for d, meth in todo:
            la = layers[d]["enc"]
            XA = Z(d, la, xs)
            if meth == "self":
                vecs = Z(b, lb, xs)
            elif meth == "direct":
                vecs = apply_map(fit_rotation(Z(d, la, tr), Z(b, lb, tr), a.ratio), XA, "mean")
            elif meth.startswith("hub-heldout:"):
                held = d if meth.endswith("donor") else b
                vecs = apply_map(hub_map(V, heldout[held], vname(d, "enc"), vname(b, "dec")), XA, "mean")
            else:
                m = hub_map(V, hubs["hub" if meth == "hub-random" else meth], vname(d, "enc"), vname(b, "dec"))
                vecs = apply_map(random_rotation(m, a.seed) if meth == "hub-random" else m, XA, "mean")
            hits = rec.outcomes(test, vecs, lb, facts)
            acc = sum(hits) / len(hits)
            rows.append({"donor": d, "recipient": b, "method": meth, "la": la, "lb": lb, "acc": acc,
                         "hits": [int(h) for h in hits]})
            seen.add((d, b, meth))
            print(f"{d:>22s} -> {b:<22s} {meth:24s} {acc:.3f}", flush=True)
            save()
        del rec
    save()
    print("->", out_path)


if __name__ == "__main__":
    main()
