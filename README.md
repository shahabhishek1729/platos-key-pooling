# PlatoGym

My little extension on top of on Hazy Research's
[Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)
(Cheng, Liu, Yau, Ré — Nov 2026). The main claim: one LLM's hidden state at a subject token (its key),
mapped by a closed-form rotation plus one global scale, can replace another LLM's key and make the
recipient recall the donor's fact.

I looked for code or data from the post, but in its absence, I just made my best guess as to how to most faithfully re-implement.

## What this adds beyond the original post

1. **A failure mode, and a fix.** Qwen2.5's hidden states have 17–33 "massive activation"
   coordinates that break the plain rotation. When Qwen is the donor, its mid-depth keys transfer at
   control level. Leaving those coordinates out of the fit keeps the method closed-form and raises
   transfer 1.3–3.2×, taking retention from 24–48% to 66–87%.
2. **Evidence that the gain comes from the masking itself.** A same-layer ablation separates it from
   layer choice. It also shows that, without masking, the layer search for Qwen pairs settles on
   artifact layers (layer 1–2).
3. **A second fact set.** The effect holds on LRE as well as on PopQA, and is stronger for well-known
   facts.
4. **One shared hub space for four models.** Fitting all four models into one space at once
   (generalized Procrustes, after masking) matches the direct pairwise maps on all 12 directions
   (hub ÷ direct: median 1.00, range 0.96–1.12). That holds when the hub is only 256-dimensional,
   and when a model is added to the hub afterwards with a single fit against it. N maps replace
   N(N−1), and none of the 8 cross-family pairs needed a map of its own.

## Results

Two model pairs, both directions. Training facts are ones both models recall (1,896 for the small
pair, 2,839 for the 7B pair). Test sets have 635 and 939 swaps. Numbers are test-set transfer
accuracy, meaning the recipient produces the donor fact's answer.

| Donor → Recipient | Plain rotation (from the original Plato's Key) | + Outlier masking | Self-swap | Retention, plain → masked | Best control |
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
(7B) of the key variance. Granite and Mistral keys have none at the layers used here. These are the
massive activations described by Sun et al. (2024, *Massive Activations in Large Language Models*).
A Frobenius-norm fit handles them badly in three ways:

- **The rotation** spends most of its fit on aligning those few coordinates rather than the rest of the key.
- **The global scale** s = ‖B̃‖/‖Ã‖ is set by them. When Qwen is the donor, this shrinks every other
  coordinate of the mapped key toward the recipient's mean.
- **When Qwen is the recipient,** small prediction errors on those coordinates corrupt the swapped-in state.

As a result, with Qwen as the donor the plain rotation is at control level at mid depth. The layer
search avoids every layer where the outliers exist and picks donor layer 1–2, before they appear.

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

### Finding 3: one shared hub space works as well as every pairwise map

The post's closing question asks whether all models are rotated views of a single shared space. I
tested that directly with all four models: Qwen2.5-1.5B, Granite-3.1-2B, Qwen2.5-7B and Mistral-7B.
The models live in spaces of 1,536 to 4,096 dimensions.

**Method** (`platogym/hub.py`):

- Each model contributes its key at two layers: the one it was read at as a donor, and the one it
  was written at as a recipient (from the pairwise runs above).
- Each view is centered, outlier-masked and scaled to unit norm. Then a map with orthonormal columns
  (W_v, of size d_v × k) takes every view into one k-dimensional hub. The maps minimize
  Σ‖X_v W_v − H‖², alternating between "the hub is the average of the mapped views" and "each W_v is
  the Procrustes solution to the hub".
- A swap from A to B goes A → hub → B, which is the pairwise map R = W_B W_Aᵀ with the same global
  scale as before. Everything stays closed-form.
- The data is the 2,597 facts all four models recall: 1,567 for training and 520 test swaps. The
  same swaps are used for every row below.

| Donor → Recipient | Direct pairwise | Hub | Hub, k = 256 | Hub, donor held out | Hub, recipient held out | Hub, no masking | Random control | Self-swap |
|---|---|---|---|---|---|---|---|---|
| Qwen-1.5B → Granite-2B | 24.2% | 23.8% | 23.3% | 23.8% | 24.2% | 3.1% | 2.3% | 36.3% |
| Granite-2B → Qwen-1.5B | 31.7% | 31.7% | 32.1% | 31.7% | 31.5% | 21.7% | 1.9% | 37.9% |
| Qwen-7B → Mistral-7B | 36.5% | 35.6% | 34.4% | 35.8% | 35.8% | 2.5% | 2.1% | 43.3% |
| Mistral-7B → Qwen-7B | 20.8% | 23.3% | 24.0% | 24.0% | 23.5% | 19.8% | 2.1% | 38.7% |
| Qwen-1.5B → Mistral-7B * | 26.5% | 26.2% | 25.6% | 26.5% | 26.3% | 2.1% | 2.3% | 43.3% |
| Granite-2B → Mistral-7B * | 42.1% | 41.7% | 40.0% | 41.7% | 41.5% | 41.7% | 1.9% | 43.3% |
| Mistral-7B → Qwen-1.5B * | 31.3% | 31.9% | 33.7% | 33.1% | 32.3% | 18.5% | 2.1% | 37.9% |
| Qwen-7B → Qwen-1.5B * | 28.5% | 28.5% | 28.8% | 29.0% | 28.1% | 27.9% | 2.5% | 37.9% |
| Qwen-1.5B → Qwen-7B * | 14.8% | 14.2% | 14.2% | 14.4% | 14.4% | 30.8% | 1.9% | 38.7% |
| Granite-2B → Qwen-7B * | 25.0% | 25.4% | 25.0% | 25.6% | 25.4% | 22.7% | 1.5% | 38.7% |
| Mistral-7B → Granite-2B * | 33.7% | 33.7% | 34.4% | 33.5% | 33.7% | 33.7% | 1.7% | 36.3% |
| Qwen-7B → Granite-2B * | 28.5% | 27.9% | 28.3% | 27.7% | 27.7% | 3.3% | 1.0% | 36.3% |
| **Median** (retention) | **28.5%** (77%) | **28.2%** (76%) | **28.6%** (77%) | **28.4%** (76%) | **27.9%** (75%) | 20.8% (54%) | 2.0% (5%) | |

\* Cross-family directions: the pairwise layer search never saw these pairs, so each model uses its
layers from its own pair.

What the table shows:

- **One space is enough.** The hub matches the 12 direct maps (hub ÷ direct: median 1.00, range
  0.96–1.12). Four maps into the hub do the work of twelve pairwise maps.
- **A new model only needs to be aligned to the hub.** In the "held out" columns, the hub is fit on
  the other three models, and the fourth is attached afterwards with one Procrustes fit to the hub
  coordinates. It is never fit against its swap partner, yet it loses nothing (median 27.9–28.4%
  vs. 28.5%).
- **The shared part is low-dimensional.** A 256-dimensional hub does as well as the full
  1,517-dimensional one, which is consistent with the post's compression result.
- **Masking matters even more here.** Without it, transfer from a Qwen donor to a non-Qwen
  recipient collapses to control level (2–3%). Transfer into a Qwen recipient loses 10–40% of its
  value (e.g. Mistral → Qwen-1.5B: 31.9% → 18.5%). Directions without Qwen are unaffected
  (Granite ↔ Mistral).
- **The one exception supports the outlier story.** Qwen-1.5B → Qwen-7B does *better* unmasked
  (30.8% vs. 14.8%). Both models come from the same family, so their massive-activation coordinates
  seem to line up with each other and carry information that transfers. Masking throws that
  information away. So outliers are shared within a family but not across families.

Caveat: the hub's dimension (1,517) is close to the number of training facts (1,567), so the training
fit is nearly exact by construction. The test-set swaps and the k = 256 hub are the real evidence.

## What this suggests

- **The shared space is in the bulk coordinates.** The geometry that transfers lives in the ordinary
  coordinates. Massive-activation coordinates are specific to a model family, probably play a
  non-semantic role (attention sinks, for example), and need to be handled separately when aligning
  models across families.
- **Four models behave like rotated views of one low-dimensional space.** Once outliers are masked,
  a single 256-dimensional hub reproduces every pairwise map. A new model can join it with one fit.
  That's a direct, if small-scale, yes to the post's universal-space question.
- **Layer choice can be distorted.** If either model in a pair has massive activations, picking layers
  by transfer accuracy can quietly settle on early layers that avoid them. That changes what "where
  facts live" looks like for that pair.

## Open questions

- Do massive activations explain part of the spread across the original 20 pairs? Pairs involving
  Qwen or other families with heavy outliers may be the ones with lower retention.
- Does the hub keep working with more models, larger models and post-trained models? And what is the
  smallest hub dimension that still works?
- Within a family, can the outlier coordinates be aligned with each other instead of masked? That is
  what Qwen-1.5B → Qwen-7B suggests.
- Does masking also help the dark-memory recovery and the compression results?

## Setup and assumptions I made along the way

- **Fact dataset:** PopQA (16 relations, 13,065 unique subject–relation facts) plus the 26 factual relations of
  [LRE](https://github.com/evandez/relations) (9,646 facts), using zero-shot templates. I chose PopQA to try and match the
  post's source and Claude found the closest match between this dataset and the properties of the data mentioned in the post (it matches the 16-relation count and the film-director example).
  - **Shortfall:** raw PopQA gives too few facts that both models in a pair recall, about 1,000–1,600 per
    pair (roughly 600–950 for training), against the post's 8,800 facts and up to 5,000 training facts.
    Many PopQA subjects are obscure or ambiguous titles ("The Rescue", "Point of View"), so even 7B
    models recall only 14–23% of them.
  - **Partial fix:** I added LRE's well-known, unambiguous facts, which models recall at 30–51%. That
    raises shared facts to 3,162–4,736 per pair (1,896–2,839 for training). That's still roughly half
    the post's scale, and about 70% of shared facts now come from LRE, so results are also reported per
    dataset (Finding 2).
  - **Not tried:** few-shot prompts (they raise recall, but the post appears to be zero-shot),
    filtering PopQA to popular subjects, and adding answer aliases for LRE.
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

I tested this on my personal laptop (Apple M5 Pro, 18/20 CPU/GPU, 48 GB of memory), and the full pipeline runs locally in ~2 hours.

Stored earlier results in `runs/v1_popqa_only/` which is a PopQA-only split with 608 training facts.
