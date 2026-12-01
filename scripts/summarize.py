"""Summarize all runs as markdown with bootstrap confidence intervals.

CIs: 95% percentile bootstrap over test swaps (2,000 resamples), resampling swaps within each run; for statistics
pooled over seeds or directions the resampling is done in every run independently and the statistic recomputed.

Usage:  uv run python scripts/summarize.py > runs/summary.md
"""

import json
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np

B = 2000
rng = np.random.default_rng(0)
SHORT = {"Qwen2.5-1.5B": "Qwen-1.5B", "granite-3.1-2b-base": "Granite-2B", "Qwen2.5-7B": "Qwen-7B",
         "Mistral-7B-v0.1": "Mistral-7B", "Falcon3-7B-Base": "Falcon3-7B", "deepseek-llm-7b-base": "DeepSeek-7B",
         "OLMo-2-1124-7B": "OLMo-2-7B", "Qwen2.5-7B-Instruct": "Qwen-7B-Instruct"}


def boot(hits_list: list[list[int]], stat) -> tuple[float, float, float]:
    """stat(list of accuracy arrays [B]) -> [B]; returns point estimate and 95% CI."""
    arrs = [np.asarray(h) for h in hits_list]
    point = float(stat([np.array([a.mean()]) for a in arrs])[0])
    samples = [a[rng.integers(0, len(a), (B, len(a)))].mean(1) for a in arrs]
    s = stat(samples)
    return point, float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def fmt(t, pct=True):
    p, lo, hi = t
    return f"{p:.1%} [{lo:.1%}, {hi:.1%}]" if pct else f"{p:.2f} [{lo:.2f}, {hi:.2f}]"


def mean_stat(xs):
    return np.mean(np.stack(xs), 0)


out = []
pr = lambda s="": out.append(s)  # noqa: E731

# ---------------------------------------------------------------- pairwise (start token, plain rotation)
pr("## Pairwise swaps (start token, plain rotation), mean over 3 seeds\n")
pr("| Donor → Recipient | Layers | Rotation | Self-swap | Retention | Masked rotation | Best control |")
pr("|---|---|---|---|---|---|---|")
pair_runs = {}
for p in sorted(Path("runs").glob("*__to__*.json")):
    if "__outl" in p.stem:
        continue
    d = json.loads(p.read_text())
    pair_runs.setdefault((d["donor"], d["recipient"]), []).append(d)
for (a, b), runs in pair_runs.items():
    rot = [r["test"]["hits"]["rotation"] for r in runs]
    slf = [r["test"]["hits"]["self_swap"] for r in runs]
    ret = boot(rot + slf, lambda xs: np.mean(np.stack(xs[: len(rot)]), 0) / np.mean(np.stack(xs[len(rot):]), 0))
    ctrl = np.mean([max(r["test"]["random_rotation"], r["test"]["shuffled_rotation"]) for r in runs])
    masked = np.mean([r["test"].get("masked_rotation", np.nan) for r in runs])
    L = runs[0]["layers"]
    pr(f"| {SHORT[a]} → {SHORT[b]} | L{L['donor']} → L{L['recipient']} | {fmt(boot(rot, mean_stat))} | "
       f"{fmt(boot(slf, mean_stat))} | {ret[0]:.0%} [{ret[1]:.0%}, {ret[2]:.0%}] | {masked:.1%} | {ctrl:.1%} |")
pr(f"\nSeeds per direction: {sorted({len(v) for v in pair_runs.values()})}. Outlier dims flagged at 20x (donor, "
   f"recipient), seed 0: " + ", ".join(f"{SHORT[a]}→{SHORT[b]} {v[0]['test'].get('n_dims_flagged_at_20x')}"
                                        for (a, b), v in pair_runs.items()))

# ---------------------------------------------------------------- fix comparison (v2, no start token)
cf = Path("runs/compare_fixes.json")
if cf.exists():
    pr("\n## Fixes for the position-0 problem (original no-start-token pipeline, same test swaps)\n")
    pr("| Donor → Recipient | Layers | Plain | Masked (ours, v2) | Drop pos-0 facts (P0rt) | Self-swap |")
    pr("|---|---|---|---|---|---|")
    for r in json.loads(cf.read_text()):
        pr(f"| {SHORT[r['donor']]} → {SHORT[r['recipient']]} | L{r['la']} → L{r['lb']} | {r['plain']:.1%} | "
           f"{r['masked']:.1%} | {r['drop-pos0']:.1%} | {r['self']:.1%} |")


# ---------------------------------------------------------------- hubs
def hub_section(files, title):
    runs = [json.loads(Path(f).read_text()) for f in files if Path(f).exists()]
    if not runs:
        return
    pr(f"\n## {title}\n")
    models = runs[0]["models"]
    methods = [m for m in ["direct", "hub", "hub-k256", "hub-heldout:donor", "hub-heldout:recipient", "hub-random"]
               if any(r["method"] == m for r in runs[0]["rows"])]
    dirs = [(a, b) for b in models for a in models if a != b]
    H = [{(r["donor"], r["recipient"], r["method"]): r["hits"] for r in run["rows"]} for run in runs]
    complete = [all((a, b, m) in h for a, b in dirs for m in methods) for h in H]  # skip runs still in progress
    runs, H = [r for r, c in zip(runs, complete) if c], [h for h, c in zip(H, complete) if c]
    if not runs:
        return
    pr(f"{len(runs)} seed(s); {runs[0]['n_train']} train facts and {len(runs[0]['test_pairs'])} test swaps "
       f"(seed 0); {len(dirs)} directions.\n")
    pr("| Method | Median transfer over directions | Median retention |")
    pr("|---|---|---|")
    for m in methods:
        hl = [h[(a, b, m)] for h in H for a, b in dirs]
        sl = [h[(b, b, "self")] for h in H for a, b in dirs]
        n = len(dirs)

        def med(xs, ns=len(H)):  # median over directions of mean over seeds
            return np.median(np.stack([np.mean(np.stack(xs[k::n]), 0) for k in range(n)]), 0)

        t = boot(hl, med)
        ret = boot(hl + sl, lambda xs: med([x / y for x, y in zip(xs[: len(hl)], xs[len(hl):])]))
        pr(f"| {m} | {fmt(t)} | {ret[0]:.0%} [{ret[1]:.0%}, {ret[2]:.0%}] |")
    # paired hub - direct difference, pooled over all directions and seeds
    for m in [x for x in methods if x not in ("direct", "hub-random")]:
        diffs = [np.asarray(h[(a, b, m)]) - np.asarray(h[(a, b, "direct")]) for h in H for a, b in dirs]
        d = np.concatenate(diffs)
        bs = [np.concatenate([x[rng.integers(0, len(x), len(x))] for x in diffs]).mean() for _ in range(500)]
        pr(f"\n{m} − direct (paired, pooled over directions and seeds): {d.mean():+.2%} "
           f"[{np.percentile(bs, 2.5):+.2%}, {np.percentile(bs, 97.5):+.2%}]")
    ratios = [np.mean([np.mean(h[(a, b, "hub")]) for h in H]) / np.mean([np.mean(h[(a, b, "direct")]) for h in H])
              for a, b in dirs]
    pr(f"\nhub ÷ direct per direction: median {median(ratios):.2f}, range {min(ratios):.2f}–{max(ratios):.2f}\n")
    pr("| Donor → Recipient | " + " | ".join(methods) + " | self |")
    pr("|---" * (len(methods) + 2) + "|")
    for a, b in dirs:
        cells = [f"{np.mean([np.mean(h[(a, b, m)]) for h in H]):.1%}" for m in methods]
        pr(f"| {SHORT[a]} → {SHORT[b]} | " + " | ".join(cells) + f" | {np.mean([np.mean(h[(b, b, 'self')]) for h in H]):.1%} |")
    return H, dirs, models


hub_section(["runs/hub/hub4.json", "runs/hub/hub4__s1.json", "runs/hub/hub4__s2.json"], "4-model hub")
res8 = hub_section(["runs/hub/hub8.json"], "8-model hub")
if res8:
    H, dirs, models = res8
    pr("\nBy model (median over the directions it is part of, hub / direct):\n")
    for m in models:
        ds = [(a, b) for a, b in dirs if m in (a, b)]
        hub = median(np.mean(H[0][(a, b, "hub")]) for a, b in ds)
        dr = median(np.mean(H[0][(a, b, "direct")]) for a, b in ds)
        pr(f"- {SHORT[m]}: {hub:.1%} / {dr:.1%}")

# ---------------------------------------------------------------- pooling donors in the hub
pools = [(Path(f"runs/hub/pool_hub4{sfx}.json"), Path(f"runs/hub/hub4{sfx}.json")) for sfx in ("", "__s1", "__s2")]
pools = [(json.loads(p.read_text()), json.loads(h.read_text())) for p, h in pools if p.exists() and h.exists()]
if pools:
    pr("\n## Pooling three donors in the hub (4-model split)\n")
    recips = sorted({r["recipient"] for P, _ in pools for r in P["rows"]})
    meths = ["pool3-hub", "pool3-hub-norm", "pool3-direct-norm"]
    pr(f"{len(pools)} seed(s). Best single donor = the donor with the highest hub transfer into that recipient "
       "(chosen with hindsight on the test set).\n")
    pr("| Recipient | Mean single donor (hub) | Best single donor | " + " | ".join(meths) +
       " | Pool of 2 (mean) | Any donor succeeds | Self |")
    pr("|---" * (len(meths) + 6) + "|")
    diffs = {m: [] for m in meths}
    for b in recips:
        cells = defaultdict(list)
        for P, Hb in pools:
            H = {(r["donor"], r["recipient"], r["method"]): np.asarray(r["hits"]) for r in Hb["rows"]}
            Pr = {r["method"]: np.asarray(r["hits"]) for r in P["rows"] if r["recipient"] == b}
            if not all(m in Pr for m in meths):
                continue
            singles = {d: H[(d, b, "hub")] for d in Hb["models"] if d != b}
            best = max(singles, key=lambda d: singles[d].mean())
            cells["mean"].append(np.mean([v.mean() for v in singles.values()]))
            cells["best"].append(singles[best].mean())
            for m in meths:
                cells[m].append(Pr[m].mean())
                diffs[m].append(Pr[m] - singles[best])
            cells["pool2"].append(np.mean([v.mean() for k, v in Pr.items() if k.startswith("pool2")]))
            cells["any"].append(np.max(np.stack(list(singles.values())), 0).mean())
            cells["self"].append(H[(b, b, "self")].mean())
        if not cells:
            continue
        f = lambda k: f"{np.mean(cells[k]):.1%}"  # noqa: E731
        pr(f"| {SHORT[b]} | {f('mean')} | {f('best')} | " + " | ".join(f(m) for m in meths) +
           f" | {f('pool2')} | {f('any')} | {f('self')} |")
    for m in meths:
        if diffs[m]:
            d = np.concatenate(diffs[m])
            bs = [np.concatenate([x[rng.integers(0, len(x), len(x))] for x in diffs[m]]).mean() for _ in range(500)]
            pr(f"\n{m} − best single donor (paired, pooled over recipients and seeds): {d.mean():+.2%} "
               f"[{np.percentile(bs, 2.5):+.2%}, {np.percentile(bs, 97.5):+.2%}]")

pt = Path("runs/predict_transfer.json")
if pt.exists():
    pr("\n## Which facts transfer (4-model hub split, direct maps, seed 0)\n")
    pr("```\n" + pt.read_text() + "\n```")
print("\n".join(out))
