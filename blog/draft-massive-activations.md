# Plato's Key Has a Few Loud Teeth: Massive Activations and Cross-LLM Key Swaps

*Abhishek Shah · DRAFT · building on [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) by Vivien Cheng, Jerry Liu, Morris Yau, and Chris Ré*

**TL;DR:** Plato's Key showed that one rotation plus one global scale is enough for one LLM to read another LLM's factual "keys". We reproduced it from scratch on a laptop and hit a problem with Qwen. A handful of *massive-activation* coordinates (about 20 out of 1,536–3,584) dominate Qwen's hidden states and break the rotation. Leaving those coordinates out of the fit raises transfer accuracy 1.3–3.2× and brings retention from 24–48% up to **66–87%**, around the original post's 73% median. The effect also holds on a second, independent fact dataset.

---

## Quick recap: swapping keys between LLMs

Ask an LLM "The capital of Germany is". Somewhere in its early-to-middle layers, the hidden state at the last token of "Germany" acts like a **key**, and later layers use it to look up the **value**, "Berlin". Plato's Key showed that you can take a *different* LLM's key for "France" and rotate it into the first model's space. Swap it in, and the model says "Paris". No gradient descent is involved, just a closed-form orthogonal Procrustes fit.

We wanted to see this for ourselves, so we rebuilt the pipeline. That meant fact datasets, recall filtering, key extraction, the rotation, the swap hook, the layer search and the controls. Our setup: four models (Qwen2.5-1.5B, Granite-3.1-2B, Qwen2.5-7B, Mistral-7B), one Apple M5 Pro, and about two hours of compute.

## The problem: some teeth on Qwen's key are very loud

Our first run with Qwen as the donor gave strange results. Transfer was barely above the random-rotation control. Stranger still, the layer search kept picking **layer 1**, where facts haven't been looked up yet.

The cause was hiding in the coordinates. From layer ~3 onward, Qwen2.5 keys have 17–29 coordinates with values around **7,000**, while every other coordinate is in single digits. Five of them hold **~92%** of the variance across keys. These are the "massive activations" described by Sun et al. (2024, *Massive Activations in Large Language Models*), and they're poison for a Frobenius-norm fit:

- **The rotation** spends most of its effort aligning those few coordinates.
- **The global scale** s = ‖B̃‖/‖Ã‖ gets set by them, which squashes everything else when Qwen is the donor.
- **When Qwen is the recipient,** small errors on those coordinates wreck the swapped-in state.

## The fix: mute the loud teeth

The fix is simple. Flag every coordinate whose standard deviation across training keys is more than 20× the median. Fit the rotation and the scale on everything else. In the recipient, set the flagged coordinates to their training mean. It's still one rotation and one scale, with no learning involved.

| Donor → Recipient | Plain rotation | + masking | Retention, plain → masked |
|---|---|---|---|
| Qwen2.5-1.5B → Granite-2B | 10.7% | **26.5%** | 27% → **79%** |
| Granite-2B → Qwen2.5-1.5B | 20.0% | **33.9%** | 42% → **87%** |
| Qwen2.5-7B → Mistral-7B | 12.0% | **38.8%** | 24% → **81%** |
| Mistral-7B → Qwen2.5-7B | 21.3% | **28.0%** | 48% → **66%** |

*Test-set transfer accuracy, 635–939 swaps per direction. Random and shuffled rotation controls stay at 1.5–3.7%.*

**Is the gain just a different layer choice?** No. At identical layers, the plain rotation from Qwen2.5-7B into Mistral gets **3.8%**, the masked one gets **38.8%**, and we see the same pattern in every direction. Without masking, mid-depth Qwen keys are essentially unreadable by another model. The plain rotation's "best layer 1" was an artifact: it was the last layer before the loud coordinates show up.

[FIGURE: plain vs. masked accuracy at matched layers, per direction]

## Bonus: it works on a different fact dataset too

The original fact set wasn't released, so we used two. **PopQA** matches the post's 16 relations. **LRE** has 26 factual relations of well-known facts, like landmarks, companies and constellations. Transfer works on both, and it's much stronger on LRE: for example, 45% on LRE vs. 24% on PopQA for Qwen-7B → Mistral. Swapped keys carry famous, unambiguous facts far better than PopQA's long tail of obscure entities.

## What this means

1. **"Rotated views of a shared space" needs an asterisk.** The shared geometry lives in the *bulk* coordinates. Models like Qwen also have a few huge, model-specific coordinates that don't belong to it. They probably play a non-semantic role, such as attention sinks, and need to be handled separately.
2. **Pick layers carefully.** If one model in a pair has massive activations, picking layers by transfer accuracy can quietly settle on early layers that avoid the outliers. That changes what "where facts live" looks like for that pair.
3. **It's cheap.** The fix is a one-line mask on top of the original method and keeps everything closed-form.

## Looking ahead

- Do massive activations explain the spread *across* the original 20 pairs? Pairs with Qwen, Gemma, or other heavy-outlier families might be the ones with lower retention.
- **One shared hub space for every model at once** (generalized Procrustes, done after masking). If all N models map into one space, you'd need N maps instead of N², which would test Plato's Key's closing question directly.
- Does masking also help the dark-memory recovery and the compression results?

Huge thanks to Vivien, Jerry, Morris and Chris for a clear, thought-provoking post. All errors here are ours. Code: [github.com/shahabhishek1729/PlatoGym](https://github.com/shahabhishek1729/PlatoGym)
