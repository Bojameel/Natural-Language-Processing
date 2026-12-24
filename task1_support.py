"""Loads and checks MultiWOZ 2.2 and scores predictions. Used by the Task 1 and LLM notebooks."""
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "task1"
OUT.mkdir(parents=True, exist_ok=True)
DATA = Path(os.environ.get("MULTIWOZ22_ROOT", str(ROOT / "data" / "raw" / "MultiWOZ_2.2")))
COMMIT = "fe0c8e65cfcd8462bd33c86e35f21addc84ca82b"
URL = "https://github.com/budzianowski/multiwoz/tree/master/data/MultiWOZ_2.2"
LABELS = ["find_hotel", "book_hotel", "find_restaurant", "book_restaurant"]
KEY = ["split", "dialogue_id", "turn_id"]
SEED = 42
WORD = r"(?u)\b\w+(?:['’]\w+)*\b"


def write_json(name, value):
    (OUT / name).write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )


def features(frame, context=True):
    if not context:
        return ("customer " + frame.user).tolist()
    return ("assistant " + frame.system + " customer " + frame.user).tolist()


def ingest():
    metadata = json.loads((ROOT / "task1_shards.json").read_text())
    if "google.colab" in sys.modules or os.environ.get("IT9002_FETCH_DATA") == "1" or not DATA.exists():
        from urllib.request import urlopen
        from time import sleep
        base = f"https://raw.githubusercontent.com/budzianowski/multiwoz/{COMMIT}/data/MultiWOZ_2.2"
        for split, expected in metadata.items():
            for name, checksum in expected.items():
                path = DATA / split / name
                if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == checksum:
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                for attempt in range(4):
                    try:
                        with urlopen(f"{base}/{split}/{name}", timeout=90) as src:
                            raw = src.read()
                        if hashlib.sha256(raw).hexdigest() != checksum:
                            raise ValueError(f"Checksum mismatch for {name}")
                        temp = path.with_suffix(".part")
                        temp.write_bytes(raw)
                        temp.replace(path)
                        break
                    except (OSError, ValueError):
                        if attempt == 3:
                            raise
                        sleep(2**attempt)
    eligible, summary, seen, checks = [], [], set(), {}
    excluded = {}
    for split, expected in zip(("train", "dev", "test"), (21856, 2485, 2473)):
        counts = Counter()
        ids = set()
        paths = sorted((DATA / split).glob("dialogues_*.json"))
        assert {f.name for f in paths} == set(metadata[split]), f"Shard list mismatch: {DATA / split}"
        for f in paths:
            raw = f.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            assert digest == metadata[split][f.name], f"Unexpected dataset revision: {f}"
            checks[f"{split}/{f.name}"] = digest
            for d in json.loads(raw):
                did = d["dialogue_id"]
                assert did not in seen and did not in ids, did
                ids.add(did)
                for i, t in enumerate(d["turns"]):
                    if t["speaker"] != "USER":
                        continue
                    counts["user_turns"] += 1
                    active = {
                        fr.get("state", {}).get("active_intent") for fr in t["frames"]
                    } - {None, "", "NONE"}
                    reason = "multiple_intents" if len(active) > 1 else "no_intent" if not active else None
                    if reason is None and next(iter(active)) not in LABELS:
                        reason = "other_intent"
                    if reason:
                        counts[reason] += 1
                        if split == "train" and reason not in excluded:
                            excluded[reason] = dict(
                                dialogue_id=did,
                                turn_id=str(t["turn_id"]),
                                customer=t["utterance"],
                                active_intents=sorted(active),
                            )
                        continue
                    label = next(iter(active))
                    previous = d["turns"][i - 1] if i else {}
                    system = previous["utterance"] if previous.get("speaker") == "SYSTEM" else ""
                    eligible.append((split, did, str(t["turn_id"]), t["utterance"], system, label))
                    counts["eligible"] += 1
                    counts["missing_system"] += int(not system)
        seen.update(ids)
        assert counts["eligible"] == expected
        assert counts["user_turns"] == sum(
            counts[k] for k in ("no_intent", "multiple_intents", "other_intent", "eligible")
        )
        summary.append(dict(split=split, dialogues=len(ids), **counts))
    assert len(seen) == 10437
    df = pd.DataFrame(eligible, columns=KEY + ["user", "system", "gold"])
    assert len(df) == 26814 and not df.duplicated(KEY).any()
    df["user_words"] = df.user.str.findall(WORD).str.len()
    df.to_csv(OUT / "turns.csv.gz", index=False, compression="gzip")
    df[KEY + ["gold"]].to_csv(OUT / "split_manifest.csv", index=False)
    write_json("shards_verified.json", checks)
    write_json("excluded_examples.json", excluded)
    summary = pd.DataFrame(summary).set_index("split")
    summary["repeated_user_rows"] = df.groupby("split").user.apply(lambda s: s.duplicated().sum())
    summary["repeated_pairs"] = [
        df[df.split == s].duplicated(["system", "user"]).sum() for s in summary.index
    ]
    summary.to_csv(OUT / "dataset_audit.csv")
    return df, summary


def read_turns():
    return pd.read_csv(OUT / "turns.csv.gz", keep_default_na=False, dtype={"turn_id": str})


def scores(gold, pred):
    gold, pred = np.asarray(gold), np.asarray(pred)
    p, r, f, s = precision_recall_fscore_support(gold, pred, labels=LABELS, zero_division=0)
    return {
        "n": len(gold),
        "accuracy": float(np.mean(gold == pred)),
        "macro_f1": float(f.mean()),
        "invalid": int((~np.isin(pred, LABELS)).sum()),
    }, pd.DataFrame(dict(label=LABELS, precision=p, recall=r, f1=f, support=s))


def save_predictions(model, frame, pred):
    assert len(pred) == len(frame)
    out = frame[KEY + ["gold"]].copy()
    out["prediction"] = list(pred)
    out.to_csv(OUT / f"pred_{model}_{frame.split.iloc[0]}.csv", index=False)


def read_predictions(model, frame):
    file = OUT / f"pred_{model}_{frame.split.iloc[0]}.csv"
    pred = pd.read_csv(file, keep_default_na=False, dtype={"turn_id": str})
    assert len(pred) == len(frame), f"{model}: unexpected prediction row count"
    aligned = frame[KEY + ["gold"]].merge(
        pred, how="left", on=KEY, validate="one_to_one", indicator=True, sort=False
    )
    assert len(aligned) == len(frame) and aligned._merge.eq("both").all()
    assert aligned.gold_x.equals(aligned.gold_y) and aligned[KEY].reset_index(drop=True).equals(
        frame[KEY].reset_index(drop=True)
    )
    return aligned.prediction.to_numpy()
