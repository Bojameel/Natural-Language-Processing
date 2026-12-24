"""Recompute the reported Task 2 numbers from the saved span predictions and check them against the saved tables.

Usage: .venv\\Scripts\\python.exe scripts\\verify_task2_outputs.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from task2_support import OUT, SLOTS, entity_scores, error_types, load_turns, read_spans  # noqa: E402

df = load_turns()
splits = {s: df[df.split == s].reset_index(drop=True) for s in ("train", "dev", "test")}
comparison = pd.read_csv(OUT / "comparison.csv").set_index("system")
per_type = pd.read_csv(OUT / "per_type.csv")

for name, row in comparison.iterrows():
    d, _ = entity_scores(splits["dev"].spans.tolist(), read_spans(name, splits["dev"]))
    t, per = entity_scores(splits["test"].spans.tolist(), read_spans(name, splits["test"]))
    assert np.isclose(d["f1"], row.dev_f1) and np.isclose(t["f1"], row.test_f1), name
    assert (t["tp"], t["fp"], t["fn"]) == (row.tp, row.fp, row.fn), name
    saved = per_type[per_type.system == name].set_index("slot").loc[SLOTS]
    assert np.allclose(
        per.set_index("slot")[["precision", "recall", "f1"]], saved[["precision", "recall", "f1"]]
    ), name

best = comparison.dev_f1.idxmax()
findings = json.loads((OUT / "findings.json").read_text(encoding="utf-8"))
assert findings["selected"] == best

test, pred = splits["test"], read_spans(best, splits["test"])
kinds = pd.Series([k for i, r in test.iterrows() for k, _, _ in error_types(r.spans, pred[i])]).value_counts()
saved_errors = pd.read_csv(OUT / "errors_all.csv", keep_default_na=False)
assert kinds.to_dict() == saved_errors.kind.value_counts().to_dict() == findings["error_counts"]

sample = pd.read_csv(OUT / "errors_review_sample.csv", keep_default_na=False)
assert len(sample) == 30 and (sample.cause != "").all(), "every sampled error should have a reviewed cause"
for name in comparison.index:  # gold column of every prediction file equals the data
    p = pd.read_csv(OUT / f"pred_{name}_test.csv", keep_default_na=False)
    assert [[tuple(x) for x in json.loads(v)] for v in p.gold] == test.spans.tolist(), name

print(
    f"Verified dev/test scores, counts and per-type metrics for {', '.join(comparison.index)}; "
    f"selection ({best}); {len(saved_errors)} error rows; 30 reviewed causes."
)
