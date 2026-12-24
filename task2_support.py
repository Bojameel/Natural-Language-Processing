"""Task 2: current-turn slot extraction on the Task 1 customer turns (MultiWOZ 2.2).

Data with character spans, BIO labels on DistilBERT word pieces, span decoding, a training-dictionary baseline,
exact-span scoring and the dialogue bootstrap. Every prediction is a set of (start, end, type) character spans in
the customer turn, so all systems are scored the same way against the original annotations.
"""
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "task2"
OUT.mkdir(parents=True, exist_ok=True)
DATA = Path(os.environ.get("MULTIWOZ22_ROOT", str(ROOT / "data" / "raw" / "MultiWOZ_2.2")))
COMMIT = "fe0c8e65cfcd8462bd33c86e35f21addc84ca82b"
INTENTS = ["find_hotel", "book_hotel", "find_restaurant", "book_restaurant"]
SLOTS = ["hotel-name", "restaurant-name", "restaurant-food", "restaurant-booktime"]
TAGS = ["O"] + [f"{p}-{s}" for s in SLOTS for p in ("B", "I")]
KEY = ["split", "dialogue_id", "turn_id"]
SEED = 42
EXPECTED = {"train": 21856, "dev": 2485, "test": 2473}


def write_json(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def fetch_if_needed(shards):
    """Download the pinned shards when they are missing (Colab or a new computer); every file is checksummed."""
    missing = [(s, n, h) for s, files in shards.items() for n, h in files.items()
               if not (DATA / s / n).exists() or hashlib.sha256((DATA / s / n).read_bytes()).hexdigest() != h]
    if not missing:
        return
    from urllib.request import urlopen
    base = f"https://raw.githubusercontent.com/budzianowski/multiwoz/{COMMIT}/data/MultiWOZ_2.2"
    for split, name, checksum in missing:
        with urlopen(f"{base}/{split}/{name}", timeout=90) as src:
            raw = src.read()
        if hashlib.sha256(raw).hexdigest() != checksum:
            raise ValueError(f"Checksum mismatch for {split}/{name}")
        (DATA / split).mkdir(parents=True, exist_ok=True)
        (DATA / split / name).write_bytes(raw)


def load_turns():
    """Same turns as Task 1 (one active intent, one of the four classes), with the customer's explicit slot spans.

    Kept spans: the four slot types with a start offset in the current customer turn. Logged and left out:
    other slot types, references to earlier turns (copy_from, no span) and state values with no span.
    A span whose offsets do not reproduce its stored value is relocated only when the value occurs exactly once.
    """
    shards = json.loads((ROOT / "task1_shards.json").read_text())
    fetch_if_needed(shards)
    rows, dropped, corrections = [], Counter(), []
    for split in ("train", "dev", "test"):
        for f in sorted((DATA / split).glob("dialogues_*.json")):
            raw = f.read_bytes()
            assert hashlib.sha256(raw).hexdigest() == shards[split][f.name], f"Unexpected dataset revision: {f}"
            for d in json.loads(raw):
                for i, t in enumerate(d["turns"]):
                    if t["speaker"] != "USER":
                        continue
                    active = {fr.get("state", {}).get("active_intent") for fr in t["frames"]} - {None, "", "NONE"}
                    if len(active) != 1 or next(iter(active)) not in INTENTS:
                        continue
                    user = t["utterance"]
                    previous = d["turns"][i - 1] if i else {}
                    system = previous["utterance"] if previous.get("speaker") == "SYSTEM" else ""
                    spans = set()
                    for fr in t["frames"]:
                        for s in fr.get("slots", []):
                            if "start" not in s:
                                dropped[(split, "reference to an earlier turn (copy_from)")] += 1
                                continue
                            if s["slot"] not in SLOTS:
                                dropped[(split, f"out-of-scope type ({s['slot']})")] += 1
                                continue
                            a, b = s["start"], s["exclusive_end"]
                            if user[a:b] != s["value"]:
                                hits = [m.start() for m in re.finditer(re.escape(s["value"]), user)]
                                record = dict(split=split, dialogue_id=d["dialogue_id"], turn_id=str(t["turn_id"]),
                                              slot=s["slot"], value=s["value"], stored_start=a, stored_end=b,
                                              stored_text=user[a:b])
                                if len(hits) != 1:
                                    corrections.append({**record, "action": "dropped (value not found once)"})
                                    dropped[(split, "offsets do not match value")] += 1
                                    continue
                                a, b = hits[0], hits[0] + len(s["value"])
                                corrections.append({**record, "action": f"relocated to {a}-{b}"})
                            spans.add((a, b, s["slot"]))
                    spans = sorted(spans)
                    for x, y in zip(spans, spans[1:]):
                        assert y[0] >= x[1], f"Overlapping spans in {d['dialogue_id']} turn {t['turn_id']}"
                    rows.append((split, d["dialogue_id"], str(t["turn_id"]), user, system, next(iter(active)), spans))
    df = pd.DataFrame(rows, columns=KEY + ["user", "system", "intent", "spans"])
    assert df.groupby("split").size().to_dict() == EXPECTED and not df.duplicated(KEY).any()
    manifest = ROOT / "outputs" / "task1" / "split_manifest.csv"
    if manifest.exists():  # same population as Task 1
        m = pd.read_csv(manifest, dtype=str)
        assert set(map(tuple, m[KEY].values)) == set(map(tuple, df[KEY].values))
    pd.DataFrame(corrections).to_csv(OUT / "span_corrections.csv", index=False)
    pd.DataFrame([dict(split=s, reason=r, spans=n) for (s, r), n in sorted(dropped.items())]).to_csv(
        OUT / "spans_left_out.csv", index=False)
    df[KEY].assign(spans=df.spans.map(json.dumps)).to_csv(OUT / "split_manifest.csv", index=False)
    return df


def span_audit(df):
    """Spans per type and split, turns with no slot, and span lengths in words."""
    rows = []
    for split, g in df.groupby("split", sort=False):
        counts = Counter(s[2] for spans in g.spans for s in spans)
        rows.append(dict(split=split, turns=len(g), turns_with_slots=int(g.spans.map(bool).sum()),
                         turns_without_slots=int((~g.spans.map(bool)).sum()), **{s: counts[s] for s in SLOTS},
                         spans=sum(counts.values())))
    audit = pd.DataFrame(rows).set_index("split")
    audit.to_csv(OUT / "span_audit.csv")
    return audit


# word pieces and BIO labels

def piece_labels(offsets, spans):
    """BIO tag for each word piece of the customer text. A piece inside a span gets B (first piece) or I.

    Returns the tags and the number of spans whose edges fall inside a piece (these cannot be represented exactly).
    """
    tags, misaligned = ["O"] * len(offsets), 0
    for a, b, slot in spans:
        inside = [k for k, (s, e) in enumerate(offsets) if s >= a and e <= b and e > s]
        cut = [k for k, (s, e) in enumerate(offsets) if s < b and e > a and not (s >= a and e <= b)]
        misaligned += int(bool(cut) or not inside)
        for n, k in enumerate(inside):
            tags[k] = ("B-" if n == 0 else "I-") + slot
    return tags, misaligned


def decode(offsets, tags):
    """Turn piece tags back into character spans. An I- tag that does not continue an entity of the same type
    starts a new entity (the usual lenient repair); the number of repairs is returned so it can be reported."""
    spans, current, repairs = [], None, 0
    for (s, e), tag in zip(offsets, tags):
        if tag == "O":
            current = None
            continue
        prefix, slot = tag.split("-", 1)
        if prefix == "I" and current is not None and current[2] == slot:
            current[1] = e
            continue
        repairs += int(prefix == "I")
        current = [s, e, slot]
        spans.append(current)
    return [tuple(x) for x in spans], repairs


def encode(tok, frame, context, max_length=128):
    """Input ids and labels. Only customer pieces carry labels; [CLS], [SEP] and assistant pieces get -100.
    The customer turn keeps all its pieces; if needed, the oldest assistant pieces are dropped."""
    users = tok(frame.user.tolist(), add_special_tokens=False, return_offsets_mapping=True)
    systems = tok(frame.system.tolist(), add_special_tokens=False)["input_ids"] if context else None
    items, stats = [], Counter()
    for k, spans in enumerate(frame.spans):
        u, off = users["input_ids"][k], users["offset_mapping"][k]
        tags, bad = piece_labels(off, spans)
        stats["misaligned_spans"] += bad
        if len(u) > max_length - 3:
            stats["truncated_customer"] += 1
            u, off, tags = u[:max_length - 3], off[:max_length - 3], tags[:max_length - 3]
        lab = [TAGS.index(t) for t in tags]
        if context:
            s = systems[k]
            budget = max_length - 3 - len(u)
            stats["truncated_context"] += int(len(s) > budget)
            s = s[-budget:] if budget else []
            ids = tok.build_inputs_with_special_tokens(s, u)
            labels = [-100] * (len(s) + 2) + lab + [-100]
        else:
            ids = tok.build_inputs_with_special_tokens(u)
            labels = [-100] + lab + [-100]
        assert len(ids) == len(labels) <= max_length
        items.append({"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels, "offsets": off})
    return items, dict(stats)


# dictionary baseline

def build_dictionary(train, min_count):
    """Every value annotated in training, lower-cased, with its most frequent slot type."""
    seen = defaultdict(Counter)
    for user, spans in zip(train.user, train.spans):
        for a, b, slot in spans:
            seen[user[a:b].lower()][slot] += 1
    return {v: c.most_common(1)[0][0] for v, c in seen.items() if sum(c.values()) >= min_count}


def dictionary_predict(dictionary, texts):
    """Longest-first, non-overlapping, whole-word matching of dictionary values in each customer turn."""
    values = sorted(dictionary, key=len, reverse=True)
    pattern = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, values)) + r")(?!\w)", re.IGNORECASE)
    return [[(m.start(), m.end(), dictionary[m.group(0).lower()]) for m in pattern.finditer(t)] for t in texts]


# scoring

def entity_scores(gold, pred):
    """Exact-match entity scores: a prediction counts only if start, end and type all equal a gold span."""
    rows, tp_all, fp_all, fn_all = [], 0, 0, 0
    for slot in SLOTS:
        tp = fp = fn = 0
        for g, p in zip(gold, pred):
            g = {x for x in g if x[2] == slot}
            p = {tuple(x) for x in p if x[2] == slot}
            tp += len(g & p); fp += len(p - g); fn += len(g - p)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        rows.append(dict(slot=slot, precision=prec, recall=rec, f1=f1, support=tp + fn, predicted=tp + fp))
        tp_all += tp; fp_all += fp; fn_all += fn
    prec = tp_all / (tp_all + fp_all) if tp_all + fp_all else 0.0
    rec = tp_all / (tp_all + fn_all) if tp_all + fn_all else 0.0
    per = pd.DataFrame(rows)
    return dict(precision=prec, recall=rec, f1=2 * prec * rec / (prec + rec) if prec + rec else 0.0,
                macro_f1=float(per.f1.mean()), tp=tp_all, fp=fp_all, fn=fn_all), per


def error_types(gold, pred):
    """Classify every mismatch in one turn: wrong type (same span), boundary (same type, overlapping),
    missed (gold with no overlapping prediction) or spurious (prediction with no overlapping gold)."""
    g = set(gold); p = {tuple(x) for x in pred}
    out, used = [], set()
    def overlap_size(x, y):
        return min(x[1], y[1]) - max(x[0], y[0])
    for x in sorted(g - p):
        same_span = sorted(y for y in p - g - used if y[:2] == x[:2])
        # pair a gold span with the same-type prediction that overlaps it most (ties: leftmost), so the table is stable
        overlap = sorted((y for y in p - g - used if y[2] == x[2] and y[0] < x[1] and x[0] < y[1]),
                         key=lambda y: (-overlap_size(x, y), y))
        if same_span:
            out.append(("wrong type", x, same_span[0])); used.add(same_span[0])
        elif overlap:
            out.append(("boundary", x, overlap[0])); used.add(overlap[0])
        else:
            out.append(("missed", x, None))
    for y in sorted(p - g - used):
        if not any(y[0] < x[1] and x[0] < y[1] for x in g - p):
            out.append(("spurious", None, y))
        else:
            out.append(("overlapping, other type", None, y))
    return out


def save_spans(name, frame, pred):
    out = frame[KEY].copy()
    out["gold"] = frame.spans.map(json.dumps).values
    out["prediction"] = [json.dumps([list(x) for x in p]) for p in pred]
    out.to_csv(OUT / f"pred_{name}_{frame.split.iloc[0]}.csv", index=False)


def read_spans(name, frame):
    p = pd.read_csv(OUT / f"pred_{name}_{frame.split.iloc[0]}.csv", dtype={"turn_id": str}, keep_default_na=False)
    assert p[KEY].reset_index(drop=True).equals(frame[KEY].reset_index(drop=True))
    return [[tuple(x) for x in json.loads(v)] for v in p.prediction]


def bootstrap(frame, systems, pairs, n=1000):
    """95% intervals for micro-F1 by resampling whole test dialogues (seed 42); paired differences in points."""
    rng = np.random.default_rng(SEED)
    dialogues = frame.dialogue_id.to_numpy()
    ids, inverse = np.unique(dialogues, return_inverse=True)
    counts = {}
    for name, pred in systems.items():
        c = np.zeros((len(frame), 3))
        for k, (g, p) in enumerate(zip(frame.spans, pred)):
            g = set(g); p = {tuple(x) for x in p}
            c[k] = len(g & p), len(p - g), len(g - p)
        counts[name] = np.array([c[inverse == d].sum(0) for d in range(len(ids))])
    def f1(t):
        return 2 * t[..., 0] / np.maximum(2 * t[..., 0] + t[..., 1] + t[..., 2], 1)
    draws = rng.integers(0, len(ids), size=(n, len(ids)))
    sampled = {k: f1(v[draws].sum(1)) for k, v in counts.items()}
    rows = [dict(system=k, low=np.percentile(v, 2.5), high=np.percentile(v, 97.5)) for k, v in sampled.items()]
    for a, b in pairs:
        diff = 100 * (sampled[a] - sampled[b])
        rows.append(dict(system=f"{a} minus {b} (points)", low=np.percentile(diff, 2.5),
                         high=np.percentile(diff, 97.5), share_above_zero=float((diff > 0).mean())))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "bootstrap.csv", index=False)
    return out


# privacy and generalisation checks

PRIVACY = {
    "phone number": r"\b0\d{9,10}\b",
    "postcode": r"(?i)\bc\.?\s?b\.?\s?\d{1,2}\s?\d?\s?[a-z]{2}\b",
    "booking reference code": r"\b(?=[A-Z0-9]*\d)(?=[A-Z0-9]*[A-Z])[A-Z0-9]{8}\b",
    "email address": r"[\w.+-]+@[\w-]+\.[\w.]+",
    "customer gives own name": r"(?i)\b(?:my name is|this is [A-Z][a-z]+ speaking|i am called)\b",
}


def privacy_scan(df):
    """Count turns whose customer or assistant text contains identifier-like strings."""
    rows = []
    for kind, pattern in PRIVACY.items():
        for side in ("user", "system"):
            hit = df[side].str.contains(pattern, regex=True)
            rows.append(dict(identifier=kind, text="customer" if side == "user" else "assistant",
                             turns=int(hit.sum()), share=float(hit.mean()),
                             example=df.loc[hit, side].iloc[0] if hit.any() else ""))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "privacy_scan.csv", index=False)
    return out


def unseen_values(train, test, systems):
    """Recall on test spans whose value (lower-cased, same type) occurs in training versus values never seen."""
    seen = {(u[a:b].lower(), t) for u, spans in zip(train.user, train.spans) for a, b, t in spans}
    rows = []
    for slot in SLOTS + ["all types"]:
        for status in ("seen in training", "not seen in training"):
            keep = [(k, x) for k, (u, spans) in enumerate(zip(test.user, test.spans)) for x in spans
                    if (slot == "all types" or x[2] == slot)
                    and (((u[x[0]:x[1]].lower(), x[2]) in seen) == (status == "seen in training"))]
            row = dict(slot=slot, values=status, test_spans=len(keep))
            for name, pred in systems.items():
                found = sum(x in {tuple(y) for y in pred[k]} for k, x in keep)
                row[f"recall_{name}"] = found / len(keep) if keep else float("nan")
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "unseen_values.csv", index=False)
    return out
