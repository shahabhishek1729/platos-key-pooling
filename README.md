# PlatoGym

My little extension on top of on Hazy Research's
[Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)
(Cheng, Liu, Yau, Ré — Nov 2026). The main claim: one LLM's hidden state at a subject token (its key),
mapped by a closed-form rotation plus one global scale, can replace another LLM's key and make the
recipient recall the donor's fact.

I looked for code or data from the post, but in its absence, I just made my best guess as to how to most faithfully re-implement.

## What this adds beyond the original post

1. **Keys from several donors add up.** For the same fact, mapping the keys of three different models
   into a recipient and averaging them transfers better than the *best* single donor, chosen with
   hindsight: +3.2 points (95% CI 2.5 to 3.9) over 4 recipients and 3 seeds. The gain shows up on every
   recipient, and it closes 10–71% of the gap between the best donor and the recipient's own key. I
   haven't found this done before. It suggests the donors' errors are partly independent around a
   shared target, which is what a common geometry would predict.
2. **Plato's Key through one shared space.** The post's Fig. 6 asks whether all models can be aligned in a
   single representation space, and it leaves "one rotation per model" untested. I fit four models into
   one hub with the multi-way Generalized Procrustes alignment of
   [Achara et al. (ICML 2026)](https://arxiv.org/abs/2602.06205), and tested it with the post's causal
   key swaps rather than retrieval. Swapping through the hub matches the direct pairwise maps on all 12
   directions (+0.1 points, CI −0.1 to +0.4). A model attached *afterwards*, with one fit against the hub
   alone, loses nothing.
3. **A pitfall when reproducing on models without a start token.** Qwen2.5 and Granite add no BOS token,
   so a subject at the start of a prompt lands on the attention-sink position. There, its key has values
   in the thousands, and about 1% of facts like this wreck the rotation fit.
   [P0rt's rerun](https://github.com/P0rt/platos-key-small-models) found this first and drops those facts.
   Dropping misses cases where the massive activations sit at position 1, though: two such facts out of
   2,839 keep Qwen-7B → Mistral at 16% instead of about 40%. Prepending a start token fixes every case.
   Every result below uses it.

## Results

Pairwise swaps with a start token and the post's plain rotation. Numbers are test-set transfer accuracy
(the recipient produces the donor fact's answer), averaged over 3 seeds of the train/val/test split, with
95% bootstrap CIs.

| Donor → Recipient | Layers | Rotation | Self-swap | Retention | Best control |
|---|---|---|---|---|---|
| Qwen2.5-1.5B → Granite-3.1-2B | L9 → L13 | 34.3% [32.1, 36.6] | 41.0% | 84% [77, 91] | 2.7% |
| Granite-3.1-2B → Qwen2.5-1.5B | L23 → L7 | 38.0% [35.8, 40.2] | 50.1% | 76% [70, 81] | 3.6% |
| Qwen2.5-7B → Mistral-7B | L20 → L7 | 40.7% [38.9, 42.4] | 50.9% | 80% [75, 85] | 2.8% |
| Mistral-7B → Qwen2.5-7B | L22 → L13 | 43.3% [41.6, 45.1] | 52.7% | 82% [78, 86] | 5.5% |
| *Post, median over 20 pairs* | | *41%* | *55%* | *73%* | *≤2.2%* |

Retention is rotation accuracy divided by self-swap accuracy. Self-swap means the recipient's own key for
the donor's subject, swapped in at the same layer. "Best control" is the higher of a random rotation and a
rotation fit on shuffled pairs. Layers come from a search on validation for seed 0 and are reused for seeds
1–2. Full tables are in [`runs/summary.md`](runs/summary.md).

### Finding 1: pooling several donors beats the best single donor

These results use the 2,666 facts all four models (Qwen2.5-1.5B, Granite-3.1-2B, Qwen2.5-7B, Mistral-7B)
recall: about 1,590 for training and about 535 test swaps per seed. For each recipient B and each test
swap, the keys for fact x from the other three models are mapped into B and averaged. The average is then
rescaled to the donors' mean norm, because averaging shrinks it (`scripts/pool_donors.py`).

| Recipient (3 seeds) | Mean single donor | Best single donor | **Pool of 3** | Pool of 2 (mean) | Any donor succeeds | Self-swap |
|---|---|---|---|---|---|---|
| Qwen2.5-1.5B | 38.5% | 40.0% | **41.2%** | 40.7% | 49.7% | 52.0% |
| Granite-3.1-2B | 34.5% | 35.6% | **39.1%** | 38.1% | 44.8% | 40.5% |
| Qwen2.5-7B | 44.7% | 46.3% | **50.5%** | 48.9% | 57.0% | 55.7% |
| Mistral-7B | 40.6% | 41.4% | **45.4%** | 44.0% | 52.6% | 51.9% |

- **Pooling beats the best donor on every recipient,** by +3.2 points on average (paired bootstrap CI
  2.5 to 3.9). Two donors already help, and three help more.
- **It doesn't need the hub.** Averaging the three direct pairwise maps in B's space works the same
  (+3.4, CI 2.6 to 4.1), and so does pooling in the hub without rescaling (+2.3). The gain comes from the
  shared geometry, not from one particular map.
- **There's room left.** In the "any donor succeeds" column, at least one single donor gets it right
  for 45–57% of facts, so a better combination than a plain average could gain more.

### Finding 2: one hub space works as well as every pairwise map

**Method** (`platogym/hub.py`, following Achara et al.'s multi-way GPA without their geometry correction):

- Each model contributes its key at two layers: the one it's read at as a donor and the one it's written at
  as a recipient (from the pairwise runs).
- Each view is centered and scaled to unit norm. Then a map with orthonormal columns, W_v (d_v × k), takes
  every view into one k-dimensional hub. The maps minimize Σ‖X_v W_v − H‖².
- A swap from A to B goes A → hub → B, which is the pairwise map R = W_B W_Aᵀ with the same global scale as
  before.

| Method (12 directions, 3 seeds) | Median transfer | Median retention | Paired difference vs. direct |
|---|---|---|---|
| Direct pairwise map (the post's) | 40.1% [38.4, 41.0] | 80% | — |
| **Hub** (k = 1,536, the largest common dim) | **39.8%** [38.5, 41.0] | 80% | +0.1 [−0.1, +0.4] |
| Hub, donor held out, then attached with one fit | 40.1% [38.6, 41.1] | 80% | +0.1 [−0.1, +0.4] |
| Hub, recipient held out, then attached with one fit | 39.7% [38.5, 41.0] | 80% | +0.1 [−0.2, +0.3] |
| Hub, k = 256 | 37.6% [36.4, 38.7] | 76% | −1.1 [−1.5, −0.8] |
| Random hub map (control) | 2.5% | 5% | |

- **One space is enough.** Hub ÷ direct is 0.98–1.04 across the 12 directions, including 8 directions
  that never had a pairwise layer search of their own.
- **A new model only has to be aligned to the hub.** In the held-out rows, the hub is fit on the other
  three models, and the fourth is attached by one Procrustes fit to the hub coordinates.
- **Most of it fits in 256 dimensions,** at a cost of about 1 point.

Scope: four models from three families, 1.5B–7B, all base models.

### Finding 3: the attention-sink pitfall, and three ways to handle it

On the original pipeline without a start token, these are the same test swaps at the same layers
(`scripts/compare_fixes.py`):

| Direction | No fix | Mask outlier coordinates | Drop facts with the subject at position 0 (P0rt) | Self-swap |
|---|---|---|---|---|
| Qwen2.5-1.5B → Granite | 3.2% | 25.5% | 30.8% | 33.8% |
| Granite → Qwen2.5-1.5B | 20.5% | 34.0% | 32.1% | 41.0% |
| Qwen2.5-7B → Mistral-7B | 3.7% | 39.3% | 16.4% | 48.3% |
| Mistral-7B → Qwen2.5-7B | 18.2% | 28.1% | 21.2% | 42.0% |

- Without a BOS token, the first token is an attention sink with massive activations. About 1% of facts
  (23 of 2,839 training facts in the 7B pair) have their subject there. Their keys then dominate the
  Frobenius-norm fit, and transfer falls to control level when Qwen is the donor.
- Masking the coordinates whose spread is more than 20× the median (my first fix) works throughout.
  Dropping position-0 facts works for the small pair but leaves two Qwen-7B facts ("The Road is a book
  written by", "The Stand is …") with massive activations at position 1. That's enough to hold
  Qwen-7B → Mistral at 16%.
- With a start token there's nothing left to mask: no coordinate passes the 20× test. The start token also
  changes what the models recall: Qwen-7B recalls 6,391 facts instead of 5,769, and Granite 5,060 instead
  of 5,392.

### Smaller notes

- **Where single-donor swaps fail** (`scripts/predict_transfer.py`): 74% of failed swaps are facts where
  even the recipient's own key fails when swapped in. Transfer is 70% when the self-swap works and 10%
  when it doesn't. Reading the recipient's MLP as a Hebbian memory ("MLPs are Hebbian Memories"), a
  retrieval margin in its feature space ranks the remaining swaps about as well as plain key cosine does
  (AUC 0.61 vs. 0.63). It doesn't pick swap layers reliably without running swaps
  (`scripts/predict_layers.py`).
- **Both fact sets work, and well-known facts transfer better** (rotation / self-swap, mean of 3 seeds):

  | Direction | LRE | PopQA |
  |---|---|---|
  | Qwen2.5-1.5B → Granite | 40% / 47% | 22% / 29% |
  | Granite → Qwen2.5-1.5B | 45% / 54% | 24% / 43% |
  | Qwen2.5-7B → Mistral-7B | 45% / 53% | 32% / 46% |
  | Mistral-7B → Qwen2.5-7B | 50% / 56% | 29% / 45% |

## Open questions

- How far does pooling go? Does it keep improving with more donors and larger models, and does a weighted
  or learned combination get closer to the "any donor succeeds" ceiling? Can pooled donors recover the
  post's dark memories better than one donor?
- Does the hub hold with all 12 of the post's models, with post-trained models, and with larger models?
- Why does the recipient's own key fail out of context for about half of the facts it knows? That's the
  main limit on transfer here.

## Setup and assumptions I made along the way

- **Fact dataset:** PopQA (16 relations, 13,065 unique subject–relation facts) plus the 26 factual relations of
  [LRE](https://github.com/evandez/relations) (9,646 facts), using zero-shot templates. I chose PopQA to try and match the
  post's source and Claude found the closest match between this dataset and the properties of the data mentioned in the post (it matches the 16-relation count and the film-director example).
  - **Shortfall:** raw PopQA gives too few facts that both models in a pair recall, about 1,000–1,600 per
    pair (roughly 600–950 for training), against the post's 8,800 facts and up to 5,000 training facts.
    Many PopQA subjects are obscure or ambiguous titles ("The Rescue", "Point of View"), so even 7B
    models recall only 17–23% of them.
  - **Partial fix:** I added LRE's well-known, unambiguous facts, which models recall at 30–51%. That
    raises shared facts to 3,103–5,118 per pair (1,868–3,063 for training). That's still well below the
    post's scale, and about two thirds of shared facts now come from LRE, so results are also reported per
    dataset.
  - **Not tried:** few-shot prompts (they raise recall, but the post appears to be zero-shot),
    filtering PopQA to popular subjects, and adding answer aliases for LRE.
- **Start token:** prepended for tokenizers that don't add one (Qwen2.5 and Granite get `<|endoftext|>`;
  Mistral already adds `<s>`), in recall, key extraction and swaps alike (`platogym/recall.py`).
- **Recall check:** greedy decoding of 10 tokens. A fact is recalled if any answer alias of at least 3
  characters appears as whole words in the first line.

  | Model | PopQA recall | LRE recall |
  |---|---|---|
  | Qwen2.5-1.5B | 11% | 30% |
  | Granite-3.1-2B | 15% | 32% |
  | Qwen2.5-7B | 17% | 43% |
  | Mistral-7B-v0.1 | 23% | 51% |

- **Splits:** 60/20/20 by subject over the facts both (or all four) models recall, for seeds 0, 1 and 2.
  Training is capped at 5,000.
- **Map:** z_B ≈ μ_B + s·R(z_A − μ_A), where R = UVᵀ comes from the SVD of B̃ᵀÃ, and s = ‖B̃‖_F / ‖Ã‖_F.
- **Layer search:** a coarse grid over the first 70% of depth on 300 validation swaps, then refined ±1
  around the best cell (seed 0). Self-swap is measured at the recipient layer the rotation picked.
- **Swap:** the recipient's residual stream at the last subject token is overwritten, at the output of
  block ℓ−1, during the prefill only.
- **Statistics:** 95% percentile bootstrap over test swaps (2,000 resamples), and paired differences for
  hub vs. direct (`scripts/summarize.py`).
- **Sanity check:** writing back a recipient's own key keeps its original answer 95–97% of the time.

I tested this on my personal laptop (Apple M5 Pro, 18/20 CPU/GPU, 48 GB of memory). Recall and keys take
about 30 minutes for all four models, and the pairwise and hub runs about 1.5 hours.

Earlier results are kept for reference. `runs/v1_popqa_only/` is a PopQA-only split with 608 training
facts. `runs/v2_nostart/` is the first version of this repo, without a start token and with outlier masking
as the fix.
