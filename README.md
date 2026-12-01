# PlatoGym

My little extension on top of on Hazy Research's
[Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)
(Cheng, Liu, Yau, Ré — Nov 2026). The main claim: one LLM's hidden state at a subject token (its key),
mapped by a closed-form rotation plus one global scale, can replace another LLM's key and make the
recipient recall the donor's fact.

I looked for code or data from the post, but in its absence, I just made my best guess as to how to most faithfully re-implement.

## Results

Two model pairs, both directions. Training facts are ones both models recall (1,896 for the small
pair, 2,839 for the 7B pair). Test sets have 635 and 939 swaps. Numbers are test-set transfer
accuracy, meaning the recipient produces the donor fact's answer.

| Donor → Recipient | Plain rotation (post's method) | + outlier masking (ours) | Self-swap | Retention, plain → masked | Best control |
|---|---|---|---|---|---|
| Qwen2.5-1.5B → Granite-3.1-2B | 10.7% | **26.5%** | 33.5% | 27% → **79%** | 2.7% |
| Granite-3.1-2B → Qwen2.5-1.5B | 20.0% | **33.9%** | 38.7% | 42% → **87%** | 3.5% |
| Qwen2.5-7B → Mistral-7B | 12.0% | **38.8%** | 48.1% | 24% → **81%** | 3.0% |
| Mistral-7B → Qwen2.5-7B | 21.3% | **28.0%** | 42.2% | 48% → **66%** | 3.7% |
| *Post, median over 20 pairs* | *41%* | — | *55%* | *73%* | *≤2.2%* |

Retention is rotation accuracy divided by self-swap accuracy. Self-swap means the recipient's own key
for the donor's subject, swapped in at the same layer. "Best control" is the higher of a random
rotation and a rotation fit on shuffled pairs.

### Finding 1: massive activations break the plain rotation, and masking them fixes it

From layer ~3 onward, Qwen2.5 keys have 17–33 "massive activation" coordinates, with values up to
~7,000 (1.5B) and ~12,000 (7B) against single digits elsewhere. Five of them hold 92% (1.5B) and 96%
(7B) of the key variance. Granite and Mistral keys
have none at the layers we use. These coordinates dominate both the Procrustes fit and the global scale.

- **Qwen as donor:** with the plain rotation, the layer search avoids every layer where the outliers
  exist and picks donor layer 1–2. At the mid-depth layers where masking works best, the plain rotation
  is at control level.
- **Qwen as recipient:** errors on the outlier coordinates corrupt the swapped-in state.

The fix: leave out of the fit every coordinate whose standard deviation is more than 20× the median
(`--outlier-ratio 20`). In the recipient, those coordinates are set to their training mean. Nothing
else changes.

**Same-layer ablation** (`scripts/ablate_same_layers.py`), with test accuracy at identical layers:

| Direction | Layers | Plain | Masked |
|---|---|---|---|
| Qwen2.5-7B → Mistral-7B | L20 → L10 | 3.8% | **38.8%** |
| Qwen2.5-1.5B → Granite | L11 → L17 | 3.1% | **26.5%** |
| Granite → Qwen2.5-1.5B | L22 → L20 | 21.3% | **33.9%** |
| Mistral-7B → Qwen2.5-7B | L8 → L17 | 18.2% | **28.0%** |
| Qwen donors, early layers (L1–2, before the outliers appear) | — | same | same |

So the gain comes from masking, not from a different layer choice. With masking, the chosen layers
also land at mid depth: 25–71% for the donor and 31–71% for the recipient. The plain rotation's
early-layer picks are artifacts.

### Finding 2: the effect holds on a second fact set, and is stronger on well-known facts

| Direction (masked) | LRE: rotation / self-swap | PopQA: rotation / self-swap |
|---|---|---|
| Qwen2.5-1.5B → Granite | 30% / 41% | 19% / 17% |
| Granite → Qwen2.5-1.5B | 43% / 46% | 16% / 25% |
| Qwen2.5-7B → Mistral-7B | 45% / 52% | 24% / 39% |
| Mistral-7B → Qwen2.5-7B | 34% / 47% | 12% / 30% |

Transfer works on both PopQA and LRE, which share no relation templates. It's much stronger on LRE's
well-known, unambiguous facts than on PopQA's long tail of entities.

## Setup and assumptions (not stated in the post)

- **Facts:** PopQA (16 relations, 13,065 unique subject–relation facts) plus the 26 factual relations of
  [LRE](https://github.com/evandez/relations) (9,646 facts), using zero-shot templates. PopQA is our best
  guess at the post's source: it matches the 16-relation count and the film-director example. Raw PopQA
  alone gives too few facts that two models both recall: about 1,000–1,600 per pair, against the post's
  8,800 facts.
- **Recall check:** greedy decoding of 10 tokens. A fact is recalled if any answer alias of at least 3
  characters appears as whole words in the first line.

  | Model | PopQA recall | LRE recall |
  |---|---|---|
  | Qwen2.5-1.5B | 10% | 30% |
  | Granite-3.1-2B | 16% | 34% |
  | Qwen2.5-7B | 14% | 40% |
  | Mistral-7B-v0.1 | 23% | 51% |

- **Splits:** 60/20/20 by subject over the facts both models recall. Training is capped at 5,000.
- **Map:** z_B ≈ μ_B + s·R(z_A − μ_A), where R = UVᵀ comes from the SVD of B̃ᵀÃ, and s = ‖B̃‖_F / ‖Ã‖_F.
- **Layer search:** a coarse grid over the first 70% of depth on 300 validation swaps, then refined ±1
  around the best cell. Self-swap is measured at the recipient layer the rotation picked.
- **Swap:** the recipient's residual stream at the last subject token is overwritten, at the output of
  block ℓ−1, during the prefill only.
- **Sanity check:** writing back a recipient's own key keeps its original answer 95–97% of the time.

## Reproduce

```bash
uv sync
mkdir -p data/lre   # put the JSON files from github.com/evandez/relations/tree/main/data/factual here
uv run python -m platogym.data
for m in Qwen/Qwen2.5-1.5B ibm-granite/granite-3.1-2b-base Qwen/Qwen2.5-7B mistralai/Mistral-7B-v0.1; do
  uv run python -m platogym.recall --model $m
done
./scripts/run_pairs.sh                                   # splits, keys, swaps -> runs/*.json
PYTHONPATH=. uv run python scripts/ablate_same_layers.py # runs/ablation_same_layers.json
```

Everything runs on one Apple M5 Pro with 48 GB of memory. The full pipeline takes about 2 hours.
`runs/v1_popqa_only/` holds earlier results on a PopQA-only split with 608 training facts.

The code lives at the repo root, not in `src/`, on purpose. In an iCloud-synced folder, macOS marks
`.pth` files hidden and Python skips them, which breaks editable installs.
