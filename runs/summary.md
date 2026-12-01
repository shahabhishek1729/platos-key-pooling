## Pairwise swaps (start token, plain rotation), mean over 3 seeds

| Donor → Recipient | Layers | Rotation | Self-swap | Retention | Masked rotation | Best control |
|---|---|---|---|---|---|---|
| Mistral-7B → Qwen-7B | L22 → L13 | 43.3% [41.6%, 45.1%] | 52.7% [51.0%, 54.5%] | 82% [78%, 86%] | 43.3% | 5.5% |
| Qwen-1.5B → Granite-2B | L9 → L13 | 34.3% [32.1%, 36.6%] | 41.0% [38.8%, 43.3%] | 84% [77%, 91%] | 34.3% | 2.7% |
| Qwen-7B → Mistral-7B | L20 → L7 | 40.7% [38.9%, 42.4%] | 50.9% [49.1%, 52.7%] | 80% [75%, 85%] | 40.7% | 2.8% |
| Granite-2B → Qwen-1.5B | L23 → L7 | 38.0% [35.8%, 40.2%] | 50.1% [47.8%, 52.4%] | 76% [70%, 81%] | 38.0% | 3.6% |

Seeds per direction: [3]. Outlier dims flagged at 20x (donor, recipient), seed 0: Mistral-7B→Qwen-7B [0, 0], Qwen-1.5B→Granite-2B [0, 0], Qwen-7B→Mistral-7B [0, 0], Granite-2B→Qwen-1.5B [0, 0]

## Fixes for the position-0 problem (original no-start-token pipeline, same test swaps)

| Donor → Recipient | Layers | Plain | Masked (ours, v2) | Drop pos-0 facts (P0rt) | Self-swap |
|---|---|---|---|---|---|
| Qwen-7B → Mistral-7B | L20 → L10 | 3.7% | 39.3% | 16.4% | 48.3% |
| Granite-2B → Qwen-1.5B | L22 → L20 | 20.5% | 34.0% | 32.1% | 41.0% |
| Mistral-7B → Qwen-7B | L8 → L17 | 18.2% | 28.1% | 21.2% | 42.0% |
| Qwen-1.5B → Granite-2B | L11 → L17 | 3.2% | 25.5% | 30.8% | 33.8% |

## 4-model hub

3 seed(s); 1590 train facts and 535 test swaps (seed 0); 12 directions.

| Method | Median transfer over directions | Median retention |
|---|---|---|
| direct | 40.1% [38.4%, 41.0%] | 80% [77%, 82%] |
| hub | 39.8% [38.5%, 41.0%] | 80% [77%, 82%] |
| hub-k256 | 37.6% [36.4%, 38.7%] | 76% [74%, 79%] |
| hub-heldout:donor | 40.1% [38.6%, 41.1%] | 80% [77%, 82%] |
| hub-heldout:recipient | 39.7% [38.5%, 41.0%] | 80% [77%, 82%] |
| hub-random | 2.5% [2.2%, 3.0%] | 5% [4%, 6%] |

hub − direct (paired, pooled over directions and seeds): +0.11% [-0.12%, +0.35%]

hub-k256 − direct (paired, pooled over directions and seeds): -1.14% [-1.51%, -0.78%]

hub-heldout:donor − direct (paired, pooled over directions and seeds): +0.13% [-0.11%, +0.38%]

hub-heldout:recipient − direct (paired, pooled over directions and seeds): +0.06% [-0.16%, +0.28%]

hub ÷ direct per direction: median 1.00, range 0.98–1.04

| Donor → Recipient | direct | hub | hub-k256 | hub-heldout:donor | hub-heldout:recipient | hub-random | self |
|---|---|---|---|---|---|---|---|
| Granite-2B → Qwen-1.5B | 38.4% | 38.7% | 37.7% | 38.8% | 39.1% | 5.2% | 52.0% |
| Qwen-7B → Qwen-1.5B | 39.7% | 39.9% | 38.5% | 40.1% | 39.5% | 4.8% | 52.0% |
| Mistral-7B → Qwen-1.5B | 35.6% | 37.0% | 34.2% | 36.3% | 36.8% | 4.6% | 52.0% |
| Qwen-1.5B → Granite-2B | 33.4% | 33.5% | 35.1% | 33.8% | 33.5% | 1.8% | 40.5% |
| Qwen-7B → Granite-2B | 35.5% | 35.6% | 35.5% | 35.9% | 35.3% | 1.8% | 40.5% |
| Mistral-7B → Granite-2B | 33.6% | 34.4% | 33.6% | 34.5% | 34.1% | 1.4% | 40.5% |
| Qwen-1.5B → Qwen-7B | 45.6% | 45.5% | 46.0% | 45.6% | 45.1% | 3.5% | 55.7% |
| Granite-2B → Qwen-7B | 44.3% | 44.4% | 43.4% | 44.2% | 44.8% | 3.3% | 55.7% |
| Mistral-7B → Qwen-7B | 45.2% | 44.2% | 43.1% | 44.2% | 43.9% | 2.7% | 55.7% |
| Qwen-1.5B → Mistral-7B | 40.6% | 39.8% | 37.0% | 40.1% | 40.0% | 1.8% | 51.9% |
| Granite-2B → Mistral-7B | 40.5% | 40.7% | 37.6% | 40.2% | 40.7% | 2.3% | 51.9% |
| Qwen-7B → Mistral-7B | 41.3% | 41.4% | 38.5% | 41.6% | 41.7% | 2.3% | 51.9% |

## Pooling three donors in the hub (4-model split)

3 seed(s). Best single donor = the donor with the highest hub transfer into that recipient (chosen with hindsight on the test set).

| Recipient | Mean single donor (hub) | Best single donor | pool3-hub | pool3-hub-norm | pool3-direct-norm | Pool of 2 (mean) | Any donor succeeds | Self |
|---|---|---|---|---|---|---|---|---|
| Mistral-7B | 40.6% | 41.4% | 43.4% | 45.4% | 45.9% | 44.0% | 52.6% | 51.9% |
| Qwen-1.5B | 38.5% | 40.0% | 40.6% | 41.2% | 40.8% | 40.7% | 49.7% | 52.0% |
| Qwen-7B | 44.7% | 46.3% | 50.8% | 50.5% | 50.6% | 48.9% | 57.0% | 55.7% |
| Granite-2B | 34.5% | 35.6% | 37.9% | 39.1% | 39.7% | 38.1% | 44.8% | 40.5% |

pool3-hub − best single donor (paired, pooled over recipients and seeds): +2.32% [+1.48%, +3.25%]

pool3-hub-norm − best single donor (paired, pooled over recipients and seeds): +3.22% [+2.53%, +3.88%]

pool3-direct-norm − best single donor (paired, pooled over recipients and seeds): +3.40% [+2.58%, +4.11%]

## Which facts transfer (4-model hub split, direct maps, seed 0)

```
{
 "n_swaps": 6420,
 "transfer_rate": 0.4032710280373832,
 "auc": {
  "self_hit": 0.8106559194326457,
  "mlp_margin": 0.5388586069670702,
  "key_margin": 0.5226098630845779,
  "key_cos": 0.48455364890856534,
  "rel_err": 0.4855018304758834
 },
 "auc_given_self_hit": {
  "mlp_margin": 0.6104111085898586,
  "key_margin": 0.5970818582169947,
  "key_cos": 0.626309539807763,
  "rel_err": 0.5893002936647287
 },
 "cv_auc": {
  "relation": 0.7732372034809036,
  "relation+self_hit": 0.8740896141225164,
  "relation+self_hit+mlp_margin": 0.8761004103560845,
  "relation+self_hit+key_margin": 0.8758208306350815,
  "relation+self_hit+all": 0.8786545369598241
 },
 "transfer_by_mlp_margin_quintile": [
  0.3317757009345794,
  0.37850467289719625,
  0.4392523364485981,
  0.46417445482866043,
  0.40264797507788164
 ],
 "transfer_by_mlp_margin_quintile_given_self_hit": [
  0.5666666666666667,
  0.6455882352941177,
  0.7275320970042796,
  0.7741007194244605,
  0.7777777777777778
 ]
}
```
