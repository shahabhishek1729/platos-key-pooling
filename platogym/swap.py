"""Fit a rotation + global scale from donor A's keys to recipient B's keys, swap, evaluate.

A swap: take test fact x (e.g. France -> Paris). Map donor A's key for x into B's space and
write it over B's state at the last subject token of a *different* fact y of the same relation
(e.g. "The capital of Germany is"). Success = B generates x's answer (Paris).

Map (orthogonal Procrustes):  z_B_hat = mu_B + s * R (z_A - mu_A),
  R = U V^T where  B~^T A~ = U S V^T  (centered train keys),  s = ||B~||_F / ||A~||_F.

Only donor *keys* are needed (precomputed by platogym.keys); only the recipient model is loaded.

Usage:  uv run python -m platogym.swap --donor Qwen2.5-1.5B --recipient ibm-granite/granite-3.1-2b-base \
            --split Qwen2.5-1.5B__granite-3.1-2b-base
Output: runs/<donor>__to__<recipient>.json
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import torch

from platogym.keys import batch_positions, facts_by_id
from platogym.recall import is_correct, load, norm, slug


# ---------------------------------------------------------------- maps
def outlier_dims(Z: torch.Tensor, ratio: float) -> torch.Tensor:
    """Massive-activation coordinates (e.g. Qwen2.5): per-dim std > ratio x median per-dim std."""
    if not ratio:
        return torch.zeros(Z.shape[1], dtype=torch.bool)
    sd = Z.std(0)
    return sd > ratio * sd.median()


def fit_rotation(ZA: torch.Tensor, ZB: torch.Tensor, outlier_ratio: float = 0.0) -> dict:
    """Procrustes on the non-outlier coordinates of each model (all coordinates if ratio=0)."""
    keepA, keepB = ~outlier_dims(ZA, outlier_ratio), ~outlier_dims(ZB, outlier_ratio)
    muA, muB = ZA.mean(0), ZB.mean(0)
    A, B = (ZA - muA)[:, keepA], (ZB - muB)[:, keepB]
    U, _, Vh = torch.linalg.svd(B.T @ A, full_matrices=False)  # (dB' x dA')
    return {"muA": muA, "muB": muB, "R": U @ Vh, "s": B.norm() / A.norm(), "keepA": keepA, "keepB": keepB}


def random_rotation(m: dict, seed: int) -> dict:
    g = torch.Generator().manual_seed(seed)
    U, _, Vh = torch.linalg.svd(torch.randn(m["R"].shape, generator=g), full_matrices=False)
    return {**m, "R": U @ Vh}


def apply_map(m: dict, X: torch.Tensor, fill: str = "keep") -> torch.Tensor:
    """Map donor keys into recipient space. Recipient outlier coordinates are not predicted:
    fill="keep" leaves them NaN, which the hook reads as "keep the recipient's own value";
    fill="mean" sets them to the recipient's training mean."""
    kA, kB = m["keepA"], m["keepB"]
    out = m["muB"].expand(len(X), -1).clone()
    if fill == "keep":
        out[:, ~kB] = float("nan")
    out[:, kB] = m["muB"][kB] + m["s"] * (X - m["muA"])[:, kA] @ m["R"].T
    return out


# ---------------------------------------------------------------- data
def load_keys(model_slug: str, name: str = "recalled", root: str = "data") -> tuple[dict[int, int], torch.Tensor]:
    """Row index per fact id, and float16 keys [n, L+1, d] (index first, then .float())."""
    d = torch.load(f"{root}/keys/{model_slug}__{name}.pt")
    return {i: r for r, i in enumerate(d["ids"])}, d["keys"]


def make_pairs(ids: list[int], facts: dict, seed: int = 0) -> list[tuple[int, int]]:
    """For each x, a recipient prompt y of the same relation whose answers don't overlap x's."""
    rng = random.Random(seed)
    by_rel = defaultdict(list)
    for i in ids:
        by_rel[facts[i]["relation"]].append(i)
    alias = {i: {norm(a) for a in facts[i]["answers"]} for i in ids}
    pairs = []
    for x in ids:
        cands = [y for y in by_rel[facts[x]["relation"]] if y != x and not (alias[x] & alias[y])]
        if cands:
            pairs.append((x, rng.choice(cands)))
    return pairs


# ---------------------------------------------------------------- recipient
class Recipient:
    def __init__(self, model: str):
        self.tok, self.m = load(model)
        self.layers = self.m.model.layers
        self._vec = self._pos = None

    def _hook(self, mod, inp, out):
        if self._vec is None:
            return
        hs = out[0] if isinstance(out, tuple) else out
        if hs.shape[1] == 1:  # incremental decoding step: the prompt was already patched
            return
        rows = torch.arange(hs.shape[0], device=hs.device)
        v = self._vec.to(hs.dtype)
        hs[rows, self._pos] = torch.where(torch.isnan(v), hs[rows, self._pos], v)  # NaN = keep own value

    def accuracy(self, pairs, vecs, layer: int, facts, target: str = "x") -> float:
        """Fraction of swaps whose output matches the target fact's answer."""
        hits = self.outcomes(pairs, vecs, layer, facts, target)
        return sum(hits) / len(hits)

    @torch.no_grad()
    def outcomes(self, pairs, vecs, layer: int, facts, target: str = "x", bs: int = 100, max_new_tokens: int = 8):
        """Patch vecs[k] into recipient prompt y_k at `layer`; per-pair hit (output matches target's answer)."""
        assert layer >= 1, "layer 0 (embeddings) not supported: some models rescale embeddings after the lookup"
        h = self.layers[layer - 1].register_forward_hook(self._hook)
        hits = []
        try:
            for i in range(0, len(pairs), bs):
                batch = pairs[i : i + bs]
                enc, pos = batch_positions(self.tok, [facts[y] for _, y in batch])
                enc = enc.to(self.m.device)
                self._vec, self._pos = vecs[i : i + bs].to(self.m.device), pos.to(self.m.device)
                gen = self.m.generate(
                    **enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=self.tok.pad_token_id
                )
                texts = self.tok.batch_decode(gen[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
                for (x, y), t in zip(batch, texts):
                    hits.append(is_correct(t, facts[x if target == "x" else y]["answers"]))
        finally:
            h.remove()
            self._vec = None
        return hits


# ---------------------------------------------------------------- experiment
def layer_grid(n_layers: int, max_frac: float = 0.7, n_points: int = 8) -> list[int]:
    hi = max(1, int(max_frac * n_layers))
    step = max(1, hi // n_points)
    return list(range(1, hi + 1, step))


def run(
    donor: str,
    recipient: str,
    split_name: str,
    seed: int = 0,
    outlier_ratio: float = 0.0,
    fill: str = "keep",
    max_val_pairs: int = 300,
    grid_points: int = 8,
    layers: tuple[int, int] | None = None,
) -> dict:
    facts = facts_by_id()
    split = json.loads(Path(f"data/splits/{split_name}.json").read_text())
    rowA, KA = load_keys(slug(donor))
    rowB, KB = load_keys(slug(recipient))
    LA, LB = KA.shape[1] - 1, KB.shape[1] - 1  # number of blocks

    def keys(K, row, ids, layer):
        return K[[row[i] for i in ids], layer].float()

    tr = split["train"]
    val_pairs = make_pairs(split["val"], facts, seed)
    random.Random(seed).shuffle(val_pairs)  # ids are sorted by source; cap a random subset for the layer search
    val_pairs = val_pairs[:max_val_pairs]
    test_pairs = make_pairs(split["test"], facts, seed + 1)
    rec = Recipient(recipient)

    def fit(la, lb, perm=None):
        ZB = keys(KB, rowB, tr, lb)
        return fit_rotation(keys(KA, rowA, tr, la), ZB if perm is None else ZB[perm], outlier_ratio)

    def rot_acc(pairs, la, lb, m=None, target="x"):
        m = m or fit(la, lb)
        vecs = apply_map(m, keys(KA, rowA, [x for x, _ in pairs], la), fill)
        return rec.accuracy(pairs, vecs, lb, facts, target=target)

    # 1) coarse grid on validation, then refine +-1 around the best cell (skipped if layers are given)
    t0, grid = time.time(), {}
    if layers:
        gA = gB = []
    else:
        gA, gB = layer_grid(LA, n_points=grid_points), layer_grid(LB, n_points=grid_points)
    if gA:
        print(f"layer search: {len(gA)}x{len(gB)} grid, {len(val_pairs)} val pairs", flush=True)
    for la in gA:
        for lb in gB:
            grid[(la, lb)] = rot_acc(val_pairs, la, lb)
        print(f"  la={la:2d} " + " ".join(f"{grid[(la, lb)]:.2f}" for lb in gB), flush=True)
    if layers:
        la, lb = layers
    else:
        best = max(grid, key=grid.get)
        for la in range(best[0] - 1, best[0] + 2):
            for lb in range(best[1] - 1, best[1] + 2):
                if 1 <= la < LA and 1 <= lb < LB and (la, lb) not in grid:
                    grid[(la, lb)] = rot_acc(val_pairs, la, lb)
        la, lb = max(grid, key=grid.get)
        print(f"best val layers: donor {la}/{LA}, recipient {lb}/{LB}  val acc {grid[(la, lb)]:.3f}  ({time.time() - t0:.0f}s)")

    # 2) test set: rotation vs self-swap vs controls
    xs = [x for x, _ in test_pairs]
    m = fit(la, lb)
    perm = torch.randperm(len(tr), generator=torch.Generator().manual_seed(seed))
    rot_hits = rec.outcomes(test_pairs, apply_map(m, keys(KA, rowA, xs, la), fill), lb, facts)
    self_hits = rec.outcomes(test_pairs, keys(KB, rowB, xs, lb), lb, facts)
    by_source = {}
    for src in sorted({facts[x].get("source", "popqa") for x in xs}):
        idx = [k for k, x in enumerate(xs) if facts[x].get("source", "popqa") == src]
        r, s = sum(rot_hits[k] for k in idx) / len(idx), sum(self_hits[k] for k in idx) / len(idx)
        by_source[src] = {"n": len(idx), "rotation": r, "self_swap": s, "retention": r / max(s, 1e-9)}
    res = {
        "rotation": sum(rot_hits) / len(rot_hits),
        "self_swap": sum(self_hits) / len(self_hits),
        "random_rotation": rot_acc(test_pairs, la, lb, random_rotation(m, seed)),
        "shuffled_rotation": rot_acc(test_pairs, la, lb, fit(la, lb, perm)),
        # how often the recipient still says y's own answer after the rotation swap
        "rotation_keeps_y": rot_acc(test_pairs, la, lb, m, target="y"),
    }
    res["retention"] = res["rotation"] / max(res["self_swap"], 1e-9)
    if not outlier_ratio:  # does outlier masking still change anything at these layers?
        mm = fit_rotation(keys(KA, rowA, tr, la), keys(KB, rowB, tr, lb), 20.0)
        res["masked_rotation"] = rot_acc(test_pairs, la, lb, mm)
        res["n_dims_flagged_at_20x"] = [int((~mm["keepA"]).sum()), int((~mm["keepB"]).sum())]
    res["hits"] = {"rotation": [int(h) for h in rot_hits], "self_swap": [int(h) for h in self_hits]}
    res["pairs"] = test_pairs
    res["by_source"] = by_source
    out = {
        "donor": slug(donor),
        "recipient": slug(recipient),
        "split": split_name,
        "n_train": len(tr),
        "n_val_pairs": len(val_pairs),
        "n_test_pairs": len(test_pairs),
        "layers": {"donor": la, "donor_depth": la / LA, "recipient": lb, "recipient_depth": lb / LB},
        "outliers": {
            "ratio": outlier_ratio,
            "fill": fill,
            "n_donor_dims_dropped": int((~m["keepA"]).sum()),
            "n_recipient_dims_dropped": int((~m["keepB"]).sum()),
        },
        "test": res,
        "val_grid": {f"{a},{b}": v for (a, b), v in sorted(grid.items())},
    }
    brief = {k: v for k, v in res.items() if k not in ("hits", "pairs")}
    print(json.dumps({"layers": out["layers"], "outliers": out["outliers"], "test": brief}, indent=2))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--donor", required=True, help="HF id or slug (keys must exist)")
    p.add_argument("--recipient", required=True, help="HF id (model is loaded)")
    p.add_argument("--split", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--outlier-ratio", type=float, default=0.0,
        help="drop coords whose std > ratio x median std from the fit (0 = off, the post's plain rotation)",
    )
    p.add_argument("--outlier-fill", choices=["keep", "mean"], default="keep",
                   help="recipient outlier coords: keep its own value, or set to train mean")
    p.add_argument("--max-val-pairs", type=int, default=300, help="random val subset used for the layer search")
    p.add_argument("--grid-points", type=int, default=8, help="~layers per model in the coarse grid")
    p.add_argument("--layers", type=int, nargs=2, help="donor and recipient layer (skips the layer search)")
    a = p.parse_args()
    out = run(
        a.donor, a.recipient, a.split, a.seed, a.outlier_ratio, a.outlier_fill, a.max_val_pairs, a.grid_points,
        tuple(a.layers) if a.layers else None,
    )
    out["seed"] = a.seed
    tag = f"__outl{a.outlier_ratio:g}-{a.outlier_fill}" if a.outlier_ratio else ""
    tag += f"__s{a.seed}" if a.seed else ""
    path = Path("runs") / f"{out['donor']}__to__{out['recipient']}{tag}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    print("->", path)


if __name__ == "__main__":
    main()
