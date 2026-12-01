"""Compare fixes for the position-0 problem on the ORIGINAL no-start-token pipeline (archived in data/v2_nostart).

For each direction of the two pairs, at the layers the masked search picked, on the same test swaps:
  plain      the post's rotation, all facts
  masked     our earlier fix: leave out coordinates whose std > 20x the median
  drop-pos0  P0rt's fix: drop facts whose last subject token is the first prompt token (train and test)
All rows use the test set with pos-0 facts removed, so they are directly comparable.
(The start-token fix needs new recall/keys/layers; it is reported separately from runs/.)

Usage:  PLATOGYM_NO_START=1 uv run python scripts/compare_fixes.py
Output: runs/compare_fixes.json
"""

import json
import os
from pathlib import Path

from transformers import AutoTokenizer

from platogym.keys import facts_by_id, subject_last_token
from platogym.models import HF
from platogym.swap import Recipient, apply_map, fit_rotation, load_keys, make_pairs

assert os.environ.get("PLATOGYM_NO_START") == "1", "run with PLATOGYM_NO_START=1"
ROOT = "data/v2_nostart"
facts = facts_by_id()
qtok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B")  # Qwen2.5-1.5B and -7B share a tokenizer
gtok = AutoTokenizer.from_pretrained("ibm-granite/granite-3.1-2b-base")


def at_pos0(i: int) -> bool:
    f = facts[i]
    return any(subject_last_token(t, f["prompt"], f["subj_span"]) == 0 for t in (qtok, gtok))


rows = []
runs = [json.loads(p.read_text()) for p in Path("runs/v2_nostart").glob("*__outl20-mean.json")]
for recipient in sorted({r["recipient"] for r in runs}):
    rec = Recipient(HF[recipient])
    for run in [r for r in runs if r["recipient"] == recipient]:
        donor, split_name = run["donor"], run["split"]
        la, lb = run["layers"]["donor"], run["layers"]["recipient"]
        split = json.loads(Path(f"{ROOT}/splits/{split_name}.json").read_text())
        rowA, KA = load_keys(donor, split_name, ROOT)
        rowB, KB = load_keys(recipient, split_name, ROOT)
        drop = {i for i in split["train"] + split["test"] if at_pos0(i)}
        test = make_pairs([i for i in split["test"] if i not in drop], facts, 1)
        xs = [x for x, _ in test]

        def Z(K, row, ids, layer):
            return K[[row[i] for i in ids], layer].float()

        tr_all, tr_drop = split["train"], [i for i in split["train"] if i not in drop]
        r = {"donor": donor, "recipient": recipient, "la": la, "lb": lb, "n_test_pairs": len(test),
             "n_train_dropped": len(tr_all) - len(tr_drop)}
        for name, tr, ratio in [("plain", tr_all, 0.0), ("masked", tr_all, 20.0), ("drop-pos0", tr_drop, 0.0)]:
            m = fit_rotation(Z(KA, rowA, tr, la), Z(KB, rowB, tr, lb), ratio)
            r[name] = rec.accuracy(test, apply_map(m, Z(KA, rowA, xs, la), "mean"), lb, facts)
        r["self"] = rec.accuracy(test, Z(KB, rowB, xs, lb), lb, facts)
        print(json.dumps(r), flush=True)
        rows.append(r)
    del rec
Path("runs/compare_fixes.json").write_text(json.dumps(rows, indent=1))
