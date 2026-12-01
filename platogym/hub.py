"""One shared "hub" space for all models (generalized Procrustes), instead of one map per pair.

Each view v = (model, layer) gives centered, outlier-masked, unit-Frobenius-norm train keys X_v (n x d_v).
We fit semi-orthogonal maps W_v (d_v x k, W_v^T W_v = I) and a hub H (n x k) to minimize
    sum_v || X_v W_v - H ||_F^2
by alternating H = mean_v X_v W_v and W_v = polar(X_v^T H), starting from the top-k PCA of [X_1 ... X_V].

A swap from donor A into recipient B goes through the hub:
    z_B_hat = mu_B + (n_B / n_A) * (z_A - mu_A) W_A W_B^T
i.e. the pairwise map with R = W_B W_A^T. N models need N maps instead of N(N-1).

Each model contributes two views: its key at the layer it used as a donor ("enc") and as a recipient
("dec") in the pairwise masked runs. A direction A -> B reads A's enc view and writes B's dec view.

Compared on the same test swaps, for all 12 ordered pairs of the 4 models:
  direct        pairwise masked Procrustes fit on the same train facts (the post's map + masking)
  hub           all 4 models fit jointly, k = largest common dim
  hub-k256      same, k = 256
  hub-unmasked  hub without outlier masking
  hub-heldout:donor / :recipient
                hub fit on the other 3 models; the held-out model (donor or recipient) is then attached
                with ONE Procrustes fit to the hub, so it is never fit against the other model directly
  hub-random    hub map with R replaced by a random semi-orthogonal matrix (control)
  self          recipient's own key (ceiling)

Usage:  uv run python -m platogym.hub
Output: runs/hub/hub4.json (rows are cached, so a rerun only evaluates what is missing)
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from platogym.keys import facts_by_id
from platogym.swap import Recipient, apply_map, fit_rotation, load_keys, make_pairs, outlier_dims, random_rotation

SPLIT = "hub4"
RATIO = 20.0
HF = {
    "Qwen2.5-1.5B": "Qwen/Qwen2.5-1.5B",
    "granite-3.1-2b-base": "ibm-granite/granite-3.1-2b-base",
    "Qwen2.5-7B": "Qwen/Qwen2.5-7B",
    "Mistral-7B-v0.1": "mistralai/Mistral-7B-v0.1",
}
OUT = Path("runs/hub/hub4.json")


def pairwise_layers() -> dict[str, dict[str, int]]:
    """enc = layer the model was read at as a donor, dec = layer it was written at as a recipient."""
    L = {}
    for p in Path("runs").glob(f"*__to__*__outl{RATIO:g}-mean.json"):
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


def fit_hub(views: dict[str, dict], k: int, iters: int = 200, tol: float = 1e-7) -> tuple[dict, list[float]]:
    """Generalized Procrustes with semi-orthogonal maps into a k-dim hub. Returns ({view: W}, loss curve)."""
    names = list(views)
    U, S, _ = torch.linalg.svd(torch.cat([views[v]["X"] for v in names], 1), full_matrices=False)
    H = U[:, :k] * S[:k] / len(names)
    losses = []
    for _ in range(iters):
        W = {v: polar(views[v]["X"].T @ H) for v in names}
        P = {v: views[v]["X"] @ W[v] for v in names}
        H = torch.stack(list(P.values())).mean(0)
        losses.append(sum(float((P[v] - H).pow(2).sum()) for v in names))
        if len(losses) > 1 and losses[-2] - losses[-1] < tol * losses[-2]:
            break
    return W, losses


def attach(view: dict, H: torch.Tensor) -> torch.Tensor:
    """Add a new model to an existing hub: one Procrustes fit of its keys to the hub coordinates."""
    return polar(view["X"].T @ H)


def hub_map(views: dict, W: dict, a: str, b: str) -> dict:
    """Pairwise map A -> B composed through the hub, in the format apply_map expects."""
    A, B = views[a], views[b]
    return {"muA": A["mu"], "muB": B["mu"], "R": W[b] @ W[a].T, "s": B["n"] / A["n"],
            "keepA": A["keep"], "keepB": B["keep"]}


def main() -> None:
    facts = facts_by_id()
    split = json.loads(Path(f"data/splits/{SPLIT}.json").read_text())
    tr = split["train"]
    test = make_pairs(split["test"], facts, 1)
    xs = [x for x, _ in test]
    layers = pairwise_layers()
    models = list(HF)
    keys = {m: load_keys(m, SPLIT) for m in models}

    def Z(m, layer, ids):
        row, K = keys[m]
        return K[[row[i] for i in ids], layer]

    def view_name(m, role):
        return f"{m}@{role}"

    def make_views(ratio, ms=models):
        return {view_name(m, r): prep(Z(m, layers[m][r], tr), ratio) for m in ms for r in ("enc", "dec")}

    # ---- fit hubs
    hubs, info = {}, {}
    V = make_views(RATIO)
    kmax = min(v["X"].shape[1] for v in V.values())
    for name, views, k in [("hub", V, kmax), ("hub-k256", V, 256)]:
        W, losses = fit_hub(views, k)
        hubs[name] = (views, W)
        info[name] = {"k": k, "iters": len(losses), "loss_first": losses[0], "loss_last": losses[-1]}
    Vu = make_views(0.0)
    ku = min(v["X"].shape[1] for v in Vu.values())
    W, losses = fit_hub(Vu, ku)
    hubs["hub-unmasked"] = (Vu, W)
    info["hub-unmasked"] = {"k": ku, "iters": len(losses), "loss_first": losses[0], "loss_last": losses[-1]}
    heldout = {}
    for m in models:
        rest = [x for x in models if x != m]
        Vr = {v: V[v] for v in V if not v.startswith(m + "@")}
        Wr, _ = fit_hub(Vr, kmax)
        H = torch.stack([Vr[v]["X"] @ Wr[v] for v in Vr]).mean(0)
        for r in ("enc", "dec"):
            Wr[view_name(m, r)] = attach(V[view_name(m, r)], H)
        heldout[m] = Wr
        info[f"hub-heldout:{m}"] = {"k": kmax, "fit_on": rest}
    # how well the views agree in the hub: mean cosine of a fact's hub coordinates across views
    W0 = hubs["hub"][1]
    P = {v: V[v]["X"] @ W0[v] for v in V}
    H0 = torch.stack(list(P.values())).mean(0)
    info["hub"]["mean_cos_to_hub"] = {
        v: float(torch.nn.functional.cosine_similarity(P[v], H0, dim=1).mean()) for v in V}
    print(json.dumps(info, indent=1), flush=True)

    # ---- evaluate
    done = json.loads(OUT.read_text())["rows"] if OUT.exists() else []
    seen = {(r["donor"], r["recipient"], r["method"]) for r in done}
    rows = list(done)

    def save():
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps({"split": SPLIT, "n_train": len(tr), "n_test_pairs": len(test),
                                   "layers": layers, "fit": info, "rows": rows}, indent=1))

    for b in models:
        lb = layers[b]["dec"]
        todo = [(a, meth) for a in models if a != b
                for meth in ("direct", "hub", "hub-k256", "hub-unmasked", "hub-heldout:donor",
                             "hub-heldout:recipient", "hub-random")
                if (a, b, meth) not in seen]
        if (b, b, "self") not in seen:
            todo.append((b, "self"))
        if not todo:
            continue
        rec = Recipient(HF[b])
        for a, meth in todo:
            la = layers[a]["enc"]
            XA = Z(a, la, xs)
            if meth == "self":
                vecs = Z(b, lb, xs)
            elif meth == "direct":
                vecs = apply_map(fit_rotation(Z(a, la, tr), Z(b, lb, tr), RATIO), XA, "mean")
            elif meth.startswith("hub-heldout:"):
                held = a if meth.endswith("donor") else b
                m = hub_map(V, heldout[held], view_name(a, "enc"), view_name(b, "dec"))
                vecs = apply_map(m, XA, "mean")
            else:
                views, W = hubs["hub" if meth == "hub-random" else meth]
                m = hub_map(views, W, view_name(a, "enc"), view_name(b, "dec"))
                if meth == "hub-random":
                    m = random_rotation(m, 0)
                vecs = apply_map(m, XA, "mean")
            acc = rec.accuracy(test, vecs, lb, facts)
            rows.append({"donor": a, "recipient": b, "method": meth, "la": la, "lb": lb, "acc": acc})
            seen.add((a, b, meth))
            print(f"{a:>20s} -> {b:<20s} {meth:26s} {acc:.3f}", flush=True)
            save()
        del rec
    save()
    print("->", OUT)


if __name__ == "__main__":
    main()
