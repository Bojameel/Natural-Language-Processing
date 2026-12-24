"""Recompute the Task 1 numbers from the saved turns and predictions and compare them with the saved tables."""
from pathlib import Path
from math import isclose
import csv
import json
import gzip
from collections import Counter

root = Path(__file__).resolve().parents[1]
out = root / "outputs/task1"
labels = ["find_hotel", "book_hotel", "find_restaurant", "book_restaurant"]
models = ["Majority", "LR_context", "SVM_context", "DistilBERT", "Qwen", "LR_user"]


def read(name):
    with (out / name).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def key(row):
    return row["split"], row["dialogue_id"], str(row["turn_id"])


def near(actual, expected):
    assert isclose(float(actual), expected, abs_tol=1e-10), (actual, expected)


manifest = read("split_manifest.csv")
gold = {key(r): r["gold"] for r in manifest}
assert len(gold) == len(manifest) == 26814
assert Counter(r["split"] for r in manifest) == {"train": 21856, "dev": 2485, "test": 2473}
ids = {s: {r["dialogue_id"] for r in manifest if r["split"] == s} for s in ("train", "dev", "test")}
assert not (ids["train"] & ids["test"] or ids["train"] & ids["dev"] or ids["test"] & ids["dev"])
comparison = {r["model"]: r for r in read("comparison.csv")}
assert set(models) == set(comparison)
details = {(r["model"], r["label"]): r for r in read("per_class.csv")}
preds = {}
for model in models:
    for split in ("dev", "test"):
        rows = read(f"pred_{model}_{split}.csv")
        decisions = {key(r): r["prediction"] for r in rows}
        expected = {k: g for k, g in gold.items() if k[0] == split}
        assert len(rows) == len(decisions) and decisions.keys() == expected.keys()
        assert all(r["gold"] == expected[key(r)] for r in rows)
        assert set(decisions.values()) <= set(labels + (["INVALID"] if model == "Qwen" else []))
        preds[model, split] = decisions
        cells = Counter((g, decisions[k]) for k, g in expected.items())
        f1s = []
        for lab in labels:
            tp = cells[lab, lab]
            support = sum(n for (a, b), n in cells.items() if a == lab)
            guessed = sum(n for (a, b), n in cells.items() if b == lab)
            precision = tp / guessed if guessed else 0
            recall = tp / support if support else 0
            f1 = 2 * tp / (guessed + support) if guessed + support else 0
            f1s.append(f1)
            if split == "test":
                record = details[model, lab]
                for metric, val in [
                    ("precision", precision), ("recall", recall), ("f1", f1), ("support", support)
                ]:
                    near(record[metric], val)
        near(comparison[model]["dev_macro_f1" if split == "dev" else "macro_f1"], sum(f1s) / 4)
        if split == "test":
            near(comparison[model]["accuracy"], sum(cells[l, l] for l in labels) / len(expected))
            near(comparison[model]["invalid"], sum(v == "INVALID" for v in decisions.values()))
            matrix = read("cm_" + model + ".csv")
            for r, lab in zip(matrix, labels, strict=True):
                assert r[""] == lab
                for column, val in r.items():
                    if column:
                        near(val, cells[lab, column])

findings = json.loads((out / "findings.json").read_text())
near(
    findings["delta_pp"],
    100 * (float(comparison["LR_context"]["macro_f1"]) - float(comparison["LR_user"]["macro_f1"])),
)
left, right = preds["LR_user", "test"], preds["LR_context", "test"]
near(findings["gained"], sum(left[k] != gold[k] and right[k] == gold[k] for k in left))
near(findings["lost"], sum(left[k] == gold[k] and right[k] != gold[k] for k in left))
winner = max(models[:-1], key=lambda m: float(comparison[m]["dev_macro_f1"]))
assert winner == findings["winner"]
with gzip.open(out / "turns.csv.gz", "rt", newline="", encoding="utf-8") as f:
    turns = {key(r): r for r in csv.DictReader(f)}

for e in read("errors_five.csv"):
    k = key(e)
    assert gold[k] != preds[winner, "test"][k] == e["prediction"]
    assert e["user"] == turns[k]["user"] and e["system"] == turns[k]["system"]

assert len({key(r) for r in read("errors_five.csv")}) >= 5
for e in read("ablation_examples.csv"):
    k = key(e)
    assert e["user_only"] == left[k] and e["context"] == right[k]
    assert (right[k] == gold[k]) == (e["direction"] == "helped")
    assert e["user"] == turns[k]["user"] and e["system"] == turns[k]["system"]

ll = json.loads((out / "llm_results.json").read_text())
selection = json.loads((out / "llm_selection.json").read_text())
assert ll["selected"] == max(ll["dev"], key=lambda v: ll["dev"][v]["macro_f1"])
letters = dict(zip("ABCD", labels))
for split, variant in [("dev", "zero_shot"), ("dev", "few_shot"), ("test", ll["selected"])]:
    lines = (
        out / f"qwen_{split}_{variant}_{selection['signature']}.jsonl"
    ).read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines]
    keys = {(split, r["dialogue_id"], str(r["turn_id"])) for r in records}
    assert len(records) == len(keys) == (2473 if split == "test" else 2485)
    assert keys == {k for k in gold if k[0] == split}
    for r in records:
        answer = r["raw"].strip()
        assert r["prediction"] == letters.get(answer, answer if answer in labels else "INVALID")
        if variant == ll["selected"]:
            assert preds["Qwen", split][split, r["dialogue_id"], str(r["turn_id"])] == r["prediction"]

print(
    "Verified permanent IDs, every test confusion matrix and all per-class metrics, dev selection, paired changes, actual errors, prompt logs and invalid responses."
)
