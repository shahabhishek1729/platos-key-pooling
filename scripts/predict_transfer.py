"""Which facts transfer? A Hebbian-memory view of the recipient's MLP.

"MLPs are Hebbian Memories" (Hazy Research, Jul 2026) models an MLP as B phi(q) = sum_i v_i K(k_i, q) with
K(k, q) = <phi(k), phi(q)>, phi(x) = act(G x) * (A x). Read that way, a swapped-in key q (the donor's key mapped
into the recipient) retrieves fact x if, in the recipient MLP's feature space, it is closer to x's own key k_x
than to any competing key k_j.

For every test swap (donor fact x written into recipient prompt y) we compute, in the RECIPIENT:
  mlp_margin   max over "right" keys - max over competing keys of cos_phi(q, k), phi = recipient's MLP at the
               patched layer (post-attention norm, then act(gate) * up). Right keys: x and same-relation facts
               with the same answer; competitors: same-relation test facts with a different answer
  key_margin   the same margin with plain cosine on centered keys (no MLP)
  key_cos      cos(q - mu, k_x - mu)
  rel_err      ||q - k_x|| / ||k_x - mu||
  self_hit     the recipient's own key for x works (the ceiling for this fact)
and report each feature's AUC for predicting a successful swap, overall and among facts whose self-swap works,
plus a cross-validated logistic regression: relation + self_hit, then + mlp_margin.

Usage:  uv run python scripts/predict_transfer.py [--split hub4] [--method direct]
Output: runs/predict_transfer.json
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from platogym.keys import facts_by_id
from platogym.recall import load, norm
from platogym.models import HF
from platogym.swap import apply_map, fit_rotation, load_keys


def auc(score: np.ndarray, y: np.ndarray) -> float:
    """Mann-Whitney AUC (ties count half)."""
    pos, neg = score[y == 1], score[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    allv = np.concatenate([pos, neg])[order]
    i = 0
    r = np.arange(1, len(order) + 1, dtype=float)
    while i < len(order):  # average ranks over ties
        j = i
        while j + 1 < len(order) and allv[j + 1] == allv[i]:
            j += 1
        r[i : j + 1] = (i + j + 2) / 2
        i = j + 1
    ranks[order] = r
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def cv_logreg_auc(X: np.ndarray, y: np.ndarray, groups: np.ndarray, folds: int = 5) -> float:
    """Out-of-fold AUC of an L2 logistic regression; folds split by group (donor fact) to avoid leakage."""
    rng = np.random.default_rng(0)
    ug = np.unique(groups)
    fold_of = dict(zip(ug, rng.integers(0, folds, len(ug))))
    f = np.array([fold_of[g] for g in groups])
    pred = np.zeros(len(y))
    for k in range(folds):
        trn, tst = f != k, f == k
        mu, sd = X[trn].mean(0), X[trn].std(0) + 1e-9
        Xt = torch.tensor((X[trn] - mu) / sd, dtype=torch.float64)
        yt = torch.tensor(y[trn], dtype=torch.float64)
        w = torch.zeros(X.shape[1] + 1, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([w], max_iter=200)

        def closure():
            opt.zero_grad()
            z = Xt @ w[:-1] + w[-1]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(z, yt) + 1e-3 * (w[:-1] ** 2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            pred[tst] = (torch.tensor((X[tst] - mu) / sd) @ w[:-1] + w[-1]).numpy()
    return auc(pred, y)


@torch.no_grad()
def phi_fn(model_id: str, layer: int):
    """Feature map of the recipient's MLP in block `layer` (the first MLP to read the patched state)."""
    _, m = load(model_id)
    blk = m.model.layers[layer]
    mlp, norm = blk.mlp, blk.post_attention_layernorm
    dev, dt = next(mlp.parameters()).device, next(mlp.parameters()).dtype

    def phi(X: torch.Tensor) -> torch.Tensor:
        out = []
        for i in range(0, len(X), 256):
            h = norm(X[i : i + 256].to(dev, dt))
            out.append((mlp.act_fn(mlp.gate_proj(h)) * mlp.up_proj(h)).float().cpu())
        return torch.cat(out)

    return phi, m


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="hub4")
    p.add_argument("--method", default="direct", choices=["direct"])
    a = p.parse_args()
    facts = facts_by_id()
    hub = json.loads(Path(f"runs/hub/{a.split}.json").read_text())
    split = json.loads(Path(f"data/splits/{a.split}.json").read_text())
    tr, test, layers = split["train"], [tuple(t) for t in hub["test_pairs"]], hub["layers"]
    xs = [x for x, _ in test]
    rows = {(r["donor"], r["recipient"], r["method"]): r for r in hub["rows"]}
    keys = {m: load_keys(m) for m in hub["models"]}

    def Z(m, layer, ids):
        row, K = keys[m]
        return K[[row[i] for i in ids], layer].float()

    by_rel = defaultdict(list)
    for x in sorted(set(xs)):
        by_rel[facts[x]["relation"]].append(x)
    alias = {x: {norm(t) for t in facts[x]["answers"]} for x in set(xs)}

    feats = defaultdict(list)
    for b in hub["models"]:
        lb = layers[b]["dec"]
        phi, model = phi_fn(HF[b], lb)
        cand = sorted(set(xs))
        cidx = {x: i for i, x in enumerate(cand)}
        KB = Z(b, lb, cand)
        mu = Z(b, lb, tr).mean(0)
        Kc = torch.nn.functional.normalize(KB - mu, dim=1)
        Pc = torch.nn.functional.normalize(phi(KB), dim=1)
        self_hits = rows[(b, b, "self")]["hits"]
        for d in hub["models"]:
            if d == b or (d, b, a.method) not in rows:
                continue
            la = layers[d]["enc"]
            fit = fit_rotation(Z(d, la, tr), Z(b, lb, tr))
            Q = apply_map(fit, Z(d, la, xs), "mean")
            Qc = torch.nn.functional.normalize(Q - mu, dim=1)
            Qp = torch.nn.functional.normalize(phi(Q), dim=1)
            hits = rows[(d, b, a.method)]["hits"]
            for k, (x, _) in enumerate(test):
                same = [j for j in by_rel[facts[x]["relation"]] if j != x]
                comp = [cidx[j] for j in same if not (alias[x] & alias[j])]  # facts with a different answer
                right = [cidx[x]] + [cidx[j] for j in same if alias[x] & alias[j]]  # x or same-answer facts
                if not comp:
                    continue
                kc, kp = Qc[k] @ Kc.T, Qp[k] @ Pc.T
                i = cidx[x]
                feats["hit"].append(hits[k])
                feats["self_hit"].append(self_hits[k])
                feats["mlp_margin"].append(float(kp[right].max() - kp[comp].max()))
                feats["key_margin"].append(float(kc[right].max() - kc[comp].max()))
                feats["key_cos"].append(float(kc[i]))
                feats["rel_err"].append(-float((Q[k] - KB[i]).norm() / (KB[i] - mu).norm()))  # sign: higher = better
                feats["relation"].append(facts[x]["relation"])
                feats["direction"].append(f"{d}->{b}")
                feats["x"].append(x)
        del model

    y = np.array(feats["hit"])
    s = np.array(feats["self_hit"])
    names = ["self_hit", "mlp_margin", "key_margin", "key_cos", "rel_err"]
    res = {"n_swaps": int(len(y)), "transfer_rate": float(y.mean()), "auc": {}, "auc_given_self_hit": {}}
    for n in names:
        v = np.array(feats[n], dtype=float)
        res["auc"][n] = auc(v, y)
        if n != "self_hit":
            res["auc_given_self_hit"][n] = auc(v[s == 1], y[s == 1])
    rels = sorted(set(feats["relation"]))
    R = np.array([[r == q for q in rels] for r in feats["relation"]], dtype=float)
    groups = np.array(feats["x"])
    base = np.column_stack([R, s])
    res["cv_auc"] = {
        "relation": cv_logreg_auc(R, y, groups),
        "relation+self_hit": cv_logreg_auc(base, y, groups),
        "relation+self_hit+mlp_margin": cv_logreg_auc(np.column_stack([base, feats["mlp_margin"]]), y, groups),
        "relation+self_hit+key_margin": cv_logreg_auc(np.column_stack([base, feats["key_margin"]]), y, groups),
        "relation+self_hit+all": cv_logreg_auc(
            np.column_stack([base] + [np.array(feats[n]) for n in names[1:]]), y, groups),
    }
    # transfer rate by mlp_margin quintile
    mm = np.array(feats["mlp_margin"])
    qs = np.quantile(mm, [0.2, 0.4, 0.6, 0.8])
    bins = np.digitize(mm, qs)
    res["transfer_by_mlp_margin_quintile"] = [float(y[bins == q].mean()) for q in range(5)]
    res["transfer_by_mlp_margin_quintile_given_self_hit"] = [
        float(y[(bins == q) & (s == 1)].mean()) for q in range(5)]
    print(json.dumps(res, indent=1))
    Path("runs/predict_transfer.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
