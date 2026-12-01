# PlatoGym

My little extension on top of on Hazy Research's
[Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)
(Cheng, Liu, Yau, Ré — Nov 2026). The main claim: one LLM's hidden state at a subject token (its key),
mapped by a closed-form rotation plus one global scale, can replace another LLM's key and make the
recipient recall the donor's fact.

I looked for code or data from the post, but in its absence, I just made my best guess as to how to most faithfully re-implement.

## What this adds beyond the original post

1. **One shared hub space for four models.** The post's Fig. 6 asks whether all models can be aligned in a
   single representation space. I fit Qwen2.5-1.5B, Granite-3.1-2B, Qwen2.5-7B and Mistral-7B into one hub
   (generalized Procrustes, still closed-form). On all 12 directions and 3 seeds, swapping through the hub
   matches the direct pairwise maps (+0.1 points, 95% CI −0.1 to +0.4). A model can also join the hub
   **afterwards, with one fit against the hub alone**, and lose nothing, even though it's never fit
   against its swap partner. N maps replace N(N−1).
2. **Which facts transfer, read through "MLPs are Hebbian Memories".** Most failures are on the
   recipient's side, not the map's. 74% of failed swaps are facts where even the recipient's own key fails
   when swapped in. Transfer is 70% when the recipient's own key works, and 10% when it doesn't. Among the
   facts the recipient *can* retrieve, how well the mapped key matches the recipient's own keys predicts
   success modestly (AUC 0.60–0.63). For example, transfer rises from 57% to 78% across quintiles of a
   Hebbian retrieval margin measured in the recipient's own MLP feature space. The MLP feature space adds
   nothing over raw keys, though. A negative result: neither this margin nor geometric similarity can
   reliably choose the swap layers without running swaps.
3. **A pitfall in reproducing on models without a start token, and the fix.** Qwen2.5 and Granite add no
   BOS token, so a subject at the very start of a prompt ("France is located in") lands on the
   attention-sink position. There, its key has activations around 7,000–12,000 instead of tens, and
   about 1% of facts like this wreck the rotation fit. [P0rt's rerun](https://github.com/P0rt/platos-key-small-models)
   found this first and drops those facts. I show that dropping misses "The Road" / "The Stand", whose
   massive activations sit at position 1. Two such facts out of 2,839 keep Qwen-7B → Mistral at 16% instead
   of about 40%. **Prepending a start token fixes every case**, and it's what every result below uses.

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

### Finding 1: one hub space works as well as every pairwise map

**Method** (`platogym/hub.py`):

- Each model contributes its key at two layers: the one it's read at as a donor and the one it's written at
  as a recipient (from the pairwise runs).
- Each view is centered and scaled to unit norm. Then a map with orthonormal columns, W_v (d_v × k), takes
  every view into one k-dimensional hub. The maps minimize Σ‖X_v W_v − H‖², alternating between "the hub
  is the average of the mapped views" and "each W_v is the Procrustes solution to the hub".
- A swap from A to B goes A → hub → B, which is the pairwise map R = W_B W_Aᵀ with the same global scale as
  before.
- The data is the 2,666 facts all four models recall: about 1,590 for training and about 535 test swaps per
  seed. Every method uses the same swaps.

| Method (12 directions, 3 seeds) | Median transfer | Median retention | Paired difference vs. direct |
|---|---|---|---|
| Direct pairwise map (the post's) | 40.1% [38.4, 41.0] | 80% | — |
| **Hub** (k = 1,536, the largest common dim) | **39.8%** [38.5, 41.0] | 80% | +0.1 [−0.1, +0.4] |
| Hub, donor held out, then attached with one fit | 40.1% [38.6, 41.1] | 80% | +0.1 [−0.1, +0.4] |
| Hub, recipient held out, then attached with one fit | 39.7% [38.5, 41.0] | 80% | +0.1 [−0.2, +0.3] |
| Hub, k = 256 | 37.6% [36.4, 38.7] | 76% | −1.1 [−1.5, −0.8] |
| Random hub map (control) | 2.5% | 5% | |

- **One space is enough.** Hub ÷ direct is 0.98–1.04 across the 12 directions. 8 of the 12 directions,
  like Qwen-1.5B → Mistral-7B, never had a pairwise layer search of their own.
- **A new model only has to be aligned to the hub.** In the held-out rows, the hub is fit on the other
  three models, and the fourth is then attached by one Procrustes fit to the hub coordinates.
- **Most of it fits in 256 dimensions**, at a cost of about 1 point. That's consistent with the post's
  compression result.

Scope: four models from three families, 1.5B–7B, all base models. The post's Fig. 6 suggests the authors
are looking at the same question with all 12 of their models.

### Finding 2: which facts transfer is mostly decided on the recipient's side

"MLPs are Hebbian Memories" (Hazy Research, Jul 2026) models an MLP as Bφ(q) = Σᵢ vᵢ ⟨φ(kᵢ), φ(q)⟩ with
φ(x) = act(Gx) ⊙ (Ax). Read that way, a swapped-in key is a query into the recipient's MLP memory. It should
retrieve the right fact when it lands closer, in φ-space, to that fact's own keys than to keys of facts with
other answers. `scripts/predict_transfer.py` scores every test swap of the 4-model split (6,420 swaps) with
the actual φ of the recipient's MLP at the patched layer:

| Predictor | AUC for "swap succeeds" | AUC among facts whose self-swap works |
|---|---|---|
| Recipient's own key works (self-swap hit) | **0.81** | — |
| Relation alone (cross-validated) | 0.77 | |
| Hebbian margin in the recipient's MLP feature space | 0.54 | **0.61** |
| Same margin on raw keys (no MLP) | 0.52 | 0.60 |
| Cosine of mapped key to recipient's own key | 0.48 | 0.63 |

- **Most failures aren't alignment errors.** Of the swaps that fail, 74% are facts where the recipient's
  *own* key also fails out of context. Transfer is 70% when the self-swap works and 10% when it doesn't.
  So retention (transfer ÷ self-swap) is the right way to judge the map, and the self-swap is close to a
  hard ceiling.
- **Among retrievable facts, map quality matters, but only modestly.** Transfer rises from 57% in the
  lowest quintile of the Hebbian margin to 78% in the highest. Still, the margin computed in the MLP's
  feature space does no better than the same margin on raw keys (0.61 vs. 0.60) or plain cosine (0.63).
  Adding it to relation + self-swap improves the cross-validated AUC only slightly, from 0.874 to 0.876.
  So the Hebbian reading is consistent with the data but doesn't explain much beyond simpler measures.
- **Negative result: choosing layers without swaps.** `scripts/predict_layers.py` scores every cell of the
  layer grid with cheap metrics and compares them with the measured validation transfer. The Hebbian
  top-1 retrieval rate tracks transfer about as well as mutual-kNN similarity (median Spearman 0.52 vs.
  0.55). The layers either one picks reach about 70% of the best cell's transfer, so the swap-based search
  is still needed. (Our grid only covers the first 70% of depth, which excludes the late layers where the
  post found mutual-kNN peaks.)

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
- With a start token there's nothing left to mask: no coordinate passes the 20× test, and masking changes
  no result. Transfer at the newly searched layers is 34–43% (Results). The start token also changes what
  the models recall: Qwen-7B recalls 6,391 facts instead of 5,769, and Granite 5,060 instead of 5,392.

### Also: the effect holds on both fact sets, and is stronger on well-known facts

| Direction (mean of 3 seeds) | LRE: rotation / self-swap | PopQA: rotation / self-swap |
|---|---|---|
| Qwen2.5-1.5B → Granite | 40% / 47% | 22% / 29% |
| Granite → Qwen2.5-1.5B | 45% / 54% | 24% / 43% |
| Qwen2.5-7B → Mistral-7B | 45% / 53% | 32% / 46% |
| Mistral-7B → Qwen2.5-7B | 50% / 56% | 29% / 45% |

## Open questions

- Does the hub still hold with all 12 of the post's models, with post-trained models, and with larger
  models? And what's the smallest hub dimension that still works?
- Why does the recipient's own key fail out of context for about half of the facts it knows? That is the
  main limit on transfer here, and it looks like a property of where and how the recipient stores the fact,
  not of the alignment.
- Is there a cheap, swap-free way to choose layers? Neither geometric similarity nor the MLP-based
  retrieval score does it reliably here.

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
