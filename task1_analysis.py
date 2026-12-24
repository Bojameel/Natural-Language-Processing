"""Tables, examples and charts made from the saved predictions."""
from itertools import combinations
import json
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from task1_support import LABELS, OUT, KEY, WORD, ROOT, SEED, features, read_predictions, scores, write_json

# Causes for the sampled errors, matched on test turn and prediction.
NOTES = ROOT / "annotations" / "task1_error_notes.csv"
# These subgroups were defined after I had seen the first test results, so they only describe.
AFFIRM = r"(?i)^\s*(?:yes|yeah|yep|yup|sure|ok|okay|please|that would|that sounds|sounds|great|perfect|absolutely|definitely|certainly|alright|all right)\b"
SERVICE = (
    r"(?i)\b(?:hotels?|guest ?houses?|rooms?|stay|nights?|lodging|accommodations?|b ?& ?b|bed and breakfast|"
    r"restaurants?|food|eat|dinner|lunch|tables?|cuisine|dine|dining)\b"
)


def macro_f1_weighted(gold_idx, pred_idx, w):
    """Macro-F1 over the four labels with integer row weights (bootstrap multiplicities). INVALID = -1."""
    k = len(LABELS)
    ok = pred_idx == gold_idx
    tp = np.bincount(gold_idx[ok], weights=w[ok], minlength=k)
    gold_n = np.bincount(gold_idx, weights=w, minlength=k)
    valid = pred_idx >= 0
    pred_n = np.bincount(pred_idx[valid], weights=w[valid], minlength=k)
    denom = gold_n + pred_n
    return float(np.mean(np.divide(2 * tp, denom, out=np.zeros(k), where=denom > 0)))


def bootstrap(test, preds, pairs, n_boot=1000):
    """Dialogue-level bootstrap: resample whole test dialogues (turns in a dialogue are related)."""
    rng = np.random.default_rng(SEED)
    codes, uniques = pd.factorize(test.dialogue_id)
    index = {lab: i for i, lab in enumerate(LABELS)}
    gold = np.array([index[g] for g in test.gold])
    enc = {m: np.array([index.get(x, -1) for x in p]) for m, p in preds.items()}
    draws = {m: [] for m in preds}
    for _ in range(n_boot):
        counts = np.bincount(rng.integers(0, len(uniques), len(uniques)), minlength=len(uniques))
        w = counts[codes].astype(float)
        for m in preds:
            draws[m].append(macro_f1_weighted(gold, enc[m], w))
    ones = np.ones(len(test))
    rows = []
    for m in preds:
        d = np.array(draws[m])
        rows.append(
            dict(
                comparison=m,
                estimate=macro_f1_weighted(gold, enc[m], ones),
                ci_low=float(np.percentile(d, 2.5)),
                ci_high=float(np.percentile(d, 97.5)),
                unit="macro_f1",
            )
        )
    for a, b in pairs:
        if a in preds and b in preds:
            d = 100 * (np.array(draws[a]) - np.array(draws[b]))
            rows.append(
                dict(
                    comparison=f"{a} - {b}",
                    estimate=100 * (
                        macro_f1_weighted(gold, enc[a], ones) - macro_f1_weighted(gold, enc[b], ones)
                    ),
                    ci_low=float(np.percentile(d, 2.5)),
                    ci_high=float(np.percentile(d, 97.5)),
                    unit="percentage_points",
                    share_of_resamples_above_zero=float(np.mean(d > 0)),
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "bootstrap.csv", index=False)
    return out


def audit_figures(df):
    labels = pd.crosstab(df.split, df.gold).reindex(index=["train", "dev", "test"], columns=LABELS)
    labels.to_csv(OUT / "class_counts.csv")
    ax = labels.div(labels.sum(axis=1), axis=0).T.plot.bar(
        color=["#17365d", "#438794", "#e7aa54"], rot=15, figsize=(7, 3.5)
    )
    ax.set_ylabel("Share of eligible turns")
    ax.set_xlabel("")
    ax.legend(title="Official split")
    ax.figure.tight_layout()
    ax.figure.savefig(OUT / "class_balance.png", dpi=160)
    plt.close(ax.figure)
    sets = {s: set(g.user) for s, g in df.groupby("split")}
    overlap = {f"{a}-{b}": len(sets[a] & sets[b]) for a, b in combinations(("train", "dev", "test"), 2)}
    conflicts = int((df.groupby("user").gold.nunique() > 1).sum())
    pairs = int((df.groupby(["system", "user"]).gold.nunique() > 1).sum())
    write_json(
        "overlap.json",
        {"unique_text_overlap": overlap, "conflicting_texts": conflicts, "conflicting_pairs": pairs},
    )
    tr = df[df.split.eq("train")].copy()
    selectors = [
        tr.user.str.fullmatch(r"(?i)yes[, ]+please[.! ]*"),
        tr.user.str.contains(r"(?i)\bno[t]?\b|n't", regex=True) & tr.user.str.len().lt(95),
        tr.user.str.contains(r"\d") & tr.user.str.len().lt(75),
    ]
    examples = []
    for reason, sel in zip(["Short reply", "Negation", "Number"], selectors):
        ex = tr[sel].iloc[0]
        tokens = re.findall(WORD, ex.user.lower())
        examples.append(
            dict(
                reason=reason,
                dialogue_id=ex.dialogue_id,
                turn_id=ex.turn_id,
                raw=ex.user,
                system=ex.system,
                tokens=" · ".join(tokens),
                gold=ex.gold,
            )
        )
    write_json("preprocessing.json", examples)
    return labels, examples


def analysis(frame, models):
    dev = frame[frame.split.eq("dev")]
    test = frame[frame.split.eq("test")].reset_index(drop=True)
    table = []
    details = []
    test_preds = {}
    for model in models:
        d = read_predictions(model, dev)
        p = read_predictions(model, test)
        test_preds[model] = p
        m, per = scores(test.gold, p)
        m["model"] = model
        m["dev_macro_f1"] = scores(dev.gold, d)[0]["macro_f1"]
        table.append(m)
        details.append(per.assign(model=model))
        order = LABELS + (["INVALID"] if model == "Qwen" else [])
        cm = confusion_matrix(test.gold, p, labels=order)[:4, :]
        pd.DataFrame(cm, index=LABELS, columns=order).to_csv(OUT / f"cm_{model}.csv")
        fig, ax = plt.subplots(figsize=(5.8, 3.6))
        ax.imshow(cm, cmap="Blues")
        for i in range(4):
            for j in range(len(order)):
                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > cm.max() * .53 else "black",
                )
        ax.set_xticks(range(len(order)), order, rotation=28, ha="right")
        ax.set_yticks(range(4), LABELS)
        ax.set(xlabel="Predicted intent", ylabel="Gold intent", title=model)
        fig.tight_layout()
        fig.savefig(OUT / f"cm_{model}.png", dpi=140)
        plt.close(fig)
    comp = pd.DataFrame(table).set_index("model")
    comp.to_csv(OUT / "comparison.csv")
    per = pd.concat(details, ignore_index=True)
    per.to_csv(OUT / "per_class.csv", index=False)
    winner = comp.drop(index="LR_user", errors="ignore").dev_macro_f1.idxmax()
    gold = test.gold.to_numpy()
    withctx = test_preds["LR_context"]
    user = test_preds["LR_user"]
    short = test.user_words.to_numpy() <= 3
    yes = test.user.str.fullmatch(r"(?i)\s*yes[\s,]+please[.!? ]*").to_numpy()
    opening = test.system.eq("").to_numpy()
    affirm = (test.user.str.contains(AFFIRM, regex=True) & test.user_words.le(8)).to_numpy()
    no_service = (~test.user.str.contains(SERVICE, regex=True)).to_numpy()
    masks = {
        "all": (np.ones(len(test), dtype=bool), "pre-specified"),
        "short_1_to_3_words": (short, "pre-specified"),
        "longer_4_plus_words": (~short, "pre-specified"),
        "exact_yes_please_variant": (yes, "pre-specified"),
        "opening_turn_no_previous_message": (opening, "post hoc"),
        "affirmation_reply_up_to_8_words": (affirm, "post hoc"),
        "customer_names_no_service": (no_service, "post hoc"),
        "customer_names_service": (~no_service, "post hoc"),
    }
    groups = []
    for name, (mask, kind) in masks.items():
        if not mask.any():
            continue
        for model in dict.fromkeys(
            ["LR_user", "LR_context", winner] + (["Qwen"] if "Qwen" in test_preds else [])
        ):
            p = test_preds[model][mask]
            g = gold[mask]
            m, _ = scores(g, p)
            m.update(
                model=model,
                group=name,
                definition=kind,
                action_accuracy=float(np.mean([a.split("_")[0] == b.split("_")[0] for a, b in zip(g, p)])),
            )
            groups.append(m)
    pd.DataFrame(groups).to_csv(OUT / "subgroups.csv", index=False)
    # Customer-only LR with its own best settings, to check the context effect is not just a tuning effect.
    sensitivity = {}
    if (OUT / "pred_LR_user_tuned_test.csv").exists():
        tuned_test = read_predictions("LR_user_tuned", test)
        tuned_dev = read_predictions("LR_user_tuned", dev)
        test_preds_all = {**test_preds, "LR_user_tuned": tuned_test}
        t = scores(test.gold, tuned_test)[0]["macro_f1"]
        sensitivity = dict(
            user_tuned_dev_macro_f1=scores(dev.gold, tuned_dev)[0]["macro_f1"],
            user_tuned_test_macro_f1=t,
            delta_pp_vs_user_tuned=float((comp.loc["LR_context", "macro_f1"] - t) * 100),
        )
    else:
        test_preds_all = dict(test_preds)
    boot = bootstrap(
        test,
        test_preds_all,
        [
            ("LR_context", "LR_user"),
            ("LR_context", "LR_user_tuned"),
            ("DistilBERT", "LR_context"),
            ("DistilBERT", "Qwen"),
        ],
    )
    gained = (withctx == gold) & (user != gold)
    lost = (withctx != gold) & (user == gold)
    demo = []
    for kind, mask in [("helped", gained), ("hurt", lost)]:
        candidates = test[mask].copy()
        if not len(candidates):
            continue
        candidates["sort"] = ~candidates.user.str.fullmatch(r"(?i)\s*yes[\s,]+please[.!? ]*")
        for j in candidates.sort_values(["sort", "user_words", "dialogue_id", "turn_id"]).head(3).index:
            demo.append(
                dict(
                    direction=kind,
                    **test.loc[j, KEY + ["user", "system", "gold"]].to_dict(),
                    user_only=user[j],
                    context=withctx[j],
                )
            )
    pd.DataFrame(demo).to_csv(OUT / "ablation_examples.csv", index=False)
    p = test_preds[winner]
    errors = test.loc[p != gold, KEY + ["system", "user", "gold", "user_words"]].copy()
    errors["prediction"] = p[p != gold]

    def pattern(row):
        if row.prediction == "INVALID":
            return "Unparseable output"
        if row.gold.split("_")[0] == row.prediction.split("_")[0]:
            return "Correct action, wrong service"
        if row.gold.split("_")[1] == row.prediction.split("_")[1]:
            return "Correct service, wrong action"
        return "Wrong action and service"
    errors["pattern"] = errors.apply(pattern, axis=1)
    errors["interpretation"] = np.where(
        errors.user_words.le(3),
        "A short reply leaves information implicit. Earlier conversation or annotation choices may explain the mismatch.",
        np.where(
            errors.pattern.eq("Correct service, wrong action"),
            "The service was recognized. The wording can mix an information request with a reservation step.",
            "Service or action cues in these two turns may be insufficient or misleading. This is a hypothesis.",
        ),
    )
    errors["cause"] = ""
    # Random sample of errors to read through (fixed seed; causes are in annotations/task1_error_notes.csv).
    errors["in_review_sample"] = errors.index.isin(
        errors.sample(n=min(30, len(errors)), random_state=SEED).index
    )
    notes_covered = 0
    if NOTES.exists() and len(errors):
        notes = pd.read_csv(NOTES, dtype=str, keep_default_na=False)
        merged = errors.reset_index().merge(
            notes, how="left", on=KEY + ["prediction"], suffixes=("", "_note")
        ).set_index("index")
        has = merged.explanation.fillna("").ne("")
        errors.loc[has[has].index, "interpretation"] = merged.loc[has, "explanation"]
        errors.loc[has[has].index, "cause"] = merged.loc[has, "cause_note"]
        notes_covered = int((has & errors.in_review_sample).sum())
    errors.to_csv(OUT / "errors_all.csv", index=False)
    errors[errors.in_review_sample].to_csv(OUT / "errors_review_sample.csv", index=False)
    if len(errors):
        pool = errors[errors.cause.ne("")] if errors.cause.ne("").sum() >= 5 else errors
        chosen = pool.sort_values(["user_words", "dialogue_id"]).groupby(
            ["cause", "pattern"], sort=False
        ).head(1)
        chosen = pd.concat([chosen, pool]).drop_duplicates(KEY).head(5)
        chosen.to_csv(OUT / "errors_five.csv", index=False)
    reviewed = errors[errors.in_review_sample & errors.cause.ne("")]
    action = lambda pred: np.array([p.split("_")[0] for p in pred])
    delta = float((comp.loc["LR_context", "macro_f1"] - comp.loc["LR_user", "macro_f1"]) * 100)
    ci = boot.set_index("comparison").loc["LR_context - LR_user"]
    write_json(
        "findings.json",
        dict(
            winner=winner,
            delta_pp=delta,
            delta_ci95=[float(ci.ci_low), float(ci.ci_high)],
            delta_share_above_zero=float(ci.share_of_resamples_above_zero),
            gained=int(gained.sum()),
            lost=int(lost.sum()),
            corrected_action=int(((action(withctx) == action(gold)) & (action(user) != action(gold))).sum()),
            lost_action=int(((action(user) == action(gold)) & (action(withctx) != action(gold))).sum()),
            test_n=len(test),
            error_patterns={str(k): int(v) for k, v in errors.pattern.value_counts().items()},
            error_review={
                "sample_size": int(errors.in_review_sample.sum()),
                "annotated": notes_covered,
                "causes": {str(k): int(v) for k, v in reviewed.cause.value_counts().items()},
            },
            sensitivity=sensitivity,
        ),
    )
    return comp, per


# Preprocessing table: each decision with a real training example before and after it, and a count on the
# training split. No test data is used here.
DEFAULT_TOKENS = r"(?u)\b\w\w+\b"
NEGATION = {"no", "not", "nor", "never"}


def _first(frame, pattern, max_len=110):
    """Return the first training row whose customer text matches the pattern (keeps the examples reproducible)."""
    hit = frame[frame.user.str.contains(pattern, regex=True) & frame.user.str.len().le(max_len)]
    return hit.iloc[0]


def _stem_tokens(text):
    """Lowercase, split with the project token pattern, then reduce each word to its Porter stem."""
    from nltk.stem import PorterStemmer
    stem = PorterStemmer().stem
    return [stem(w) for w in re.findall(WORD, text.lower())]


def preprocessing_evidence(df):
    """Build the before/after table for every preprocessing decision of the TF-IDF branch, from training data only."""
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
    tr = df[df.split.eq("train")].reset_index(drop=True)
    user = tr.user.str.lower()
    proj = user.str.findall(WORD)
    dflt = user.str.findall(DEFAULT_TOKENS)
    texts = features(tr)
    audit = pd.read_csv(OUT / "dataset_audit.csv").set_index("split").loc["train"]
    excluded = json.loads((OUT / "excluded_examples.json").read_text(encoding="utf-8"))
    rows = []

    def add(step, decision, why, ex, before, after, effect):
        rows.append(
            dict(
                step=step,
                decision=decision,
                justification=why,
                example=ex,
                before=before,
                after=after,
                measured_effect=effect,
            )
        )
    # 1. Turn selection
    m = excluded["multiple_intents"]
    add(
        "Turn selection",
        "Keep a customer turn only if it has exactly one active intent and it is one of the four targets",
        "A single gold label is needed for four-way classification; mixed turns have no single correct answer.",
        f"{m['dialogue_id']} / {m['turn_id']}",
        f"{m['customer']}  [active intents: {', '.join(m['active_intents'])}]",
        "excluded (multiple intents)",
        f"train customer turns {int(audit.user_turns):,} → kept {int(audit.eligible):,} (no intent {int(audit.no_intent):,}; multiple {int(audit.multiple_intents):,}; other services {int(audit.other_intent):,})",
    )
    # 2. Context pairing
    ex = tr[tr.user.str.fullmatch(r"(?i)yes[, ]+please[.! ]*")].iloc[0]
    opening = int(tr.system.eq("").sum())
    add(
        "Context pairing",
        "Join the immediately preceding assistant turn and the customer turn, each behind a speaker word",
        "Short replies such as 'Yes, please' carry no service or action by themselves; the assistant's offer does.",
        f"{ex.dialogue_id} / {ex.turn_id}",
        f"SYSTEM: {ex.system} | USER: {ex.user}",
        features(tr.iloc[[ex.name]])[0],
        f"{opening:,} training turns ({opening/len(tr):.1%}) open a dialogue and get an empty assistant part; no later turns, labels or slot values are added",
    )
    # 3. Lowercasing
    ex = _first(tr, r"\b(?:[A-Z][a-z]+ ){1,2}(?:Hotel|House|Restaurant|Guesthouse|Lodge|Inn)\b")
    cased = {w for t in texts for w in re.findall(WORD, t)}
    lower = {w.lower() for w in cased}
    add(
        "Lowercasing",
        "Lowercase all text before TF-IDF",
        "Customers type names and words in mixed case ('Hotel', 'hotel'); case does not change the intent.",
        f"{ex.dialogue_id} / {ex.turn_id}",
        ex.user,
        ex.user.lower(),
        f"training word types {len(cased):,} → {len(lower):,} ({len(lower)/len(cased)-1:+.1%})",
    )
    # 4. Tokenization
    ex = _first(
        tr, r"(?i)\bi\b.*n't\b.*\b\d\b|\b\d\b.*\bi\b.*n't\b", 140
    ) if tr.user.str.contains(r"(?i)\bi\b.*n't\b.*\b\d\b").any() else _first(tr, r"(?i)n't\b")
    changed = float((proj.str.len() != dflt.str.len()).mean())
    digit = float(user.str.contains(r"\b\d\b").mean())
    apos = float(user.str.contains(r"\w['’]\w").mean())
    add(
        "Tokenization",
        "Word tokens that keep one-character words, numbers and apostrophe words (pattern WORD)",
        "Party sizes ('for 2'), the pronoun 'I' and contractions ('don't') are booking and negation cues; the default pattern drops single characters and splits 'don't'.",
        f"{ex.dialogue_id} / {ex.turn_id}",
        " · ".join(re.findall(DEFAULT_TOKENS, ex.user.lower())) + "  (default pattern)",
        " · ".join(re.findall(WORD, ex.user.lower())),
        f"{changed:.1%} of training customer turns tokenise differently; {digit:.1%} contain a one-digit number and {apos:.1%} an apostrophe word that the default pattern loses or splits",
    )
    # 5. Stop words
    sw = proj.apply(lambda t: [w for w in t if w not in ENGLISH_STOP_WORDS])
    empty = int(sw.str.len().eq(0).sum())
    neg = float(proj.apply(lambda t: any(w in NEGATION for w in t)).mean())
    ex = tr[tr.user.str.fullmatch(r"(?i)no,? i do not\.?|no,? thank you\.?")].iloc[0]
    add(
        "Stop words",
        "Keep stop words (no stop-word removal)",
        "The standard list contains 'no', 'not', 'please', 'I' and 'for', which separate declining, accepting and booking.",
        f"{ex.dialogue_id} / {ex.turn_id}",
        " · ".join(re.findall(WORD, ex.user.lower())),
        " · ".join(
            w for w in re.findall(WORD, ex.user.lower()) if w not in ENGLISH_STOP_WORDS
        ) or "(empty — every word removed)",
        f"removal would delete {1-sw.str.len().sum()/proj.str.len().sum():.1%} of training customer tokens, empty {empty:,} turns and remove a negation word from {neg:.1%} of turns",
    )
    # 6. Stemming
    ex = _first(tr, r"(?i)\bbooked\b|\bbooking\b")
    stemmed = {s for w in lower for s in _stem_tokens(w)}
    add(
        "Stemming",
        "Do not stem words",
        "Stemming merges 'booked' (a finished booking) with 'book' and 'booking'; the tense separates confirmations from requests.",
        f"{ex.dialogue_id} / {ex.turn_id}",
        " · ".join(re.findall(WORD, ex.user.lower())),
        " · ".join(_stem_tokens(ex.user)),
        f"training word types {len(lower):,} → {len(stemmed):,} after Porter stemming ({len(stemmed)/len(lower)-1:+.1%})",
    )
    # 7. Minimum document frequency
    v1 = TfidfVectorizer(min_df=1, token_pattern=WORD).fit(texts)
    v2 = TfidfVectorizer(min_df=2, token_pattern=WORD).fit(texts)
    once = set(v1.vocabulary_) - set(v2.vocabulary_)
    ex = tr[tr.system.str.contains(r"[Rr]eference number is\s*:?\s*\w{8}")].iloc[0]
    sys_tokens = re.findall(WORD, ex.system.lower())
    b2 = TfidfVectorizer(ngram_range=(1, 2), min_df=1, token_pattern=WORD).fit(texts)
    b22 = TfidfVectorizer(ngram_range=(1, 2), min_df=2, token_pattern=WORD).fit(texts)
    add(
        "Minimum document frequency",
        "Drop features that occur in fewer than 2 training documents (min_df = 2, chosen on dev)",
        "Most one-off words are booking reference codes and typos that can never recur in new dialogues.",
        f"{ex.dialogue_id} / {ex.turn_id}",
        "assistant tokens: " + " · ".join(sys_tokens),
        "assistant tokens kept: " + " · ".join(w for w in sys_tokens if w not in once),
        f"{len(once):,} of {len(v1.vocabulary_):,} training word types occur once; 1–2-gram features {len(b2.vocabulary_):,} → {len(b22.vocabulary_):,}",
    )
    # 8. Word pairs (n-grams)
    ex = _first(tr, r"(?i)\bdon't want\b|\bdo not want\b", 120)
    toks = re.findall(WORD, ex.user.lower())
    u2 = TfidfVectorizer(min_df=2, token_pattern=WORD).fit(texts)
    add(
        "Word n-grams",
        "Use single words and adjacent word pairs (1–2-grams, chosen on dev)",
        "Pairs keep short phrases whose meaning depends on order, such as 'don't want' or 'book it'.",
        f"{ex.dialogue_id} / {ex.turn_id}",
        " · ".join(toks),
        " · ".join(toks + [f"{a} {b}" for a, b in zip(toks, toks[1:])][:6]) + " …",
        f"features with min_df 2: {len(u2.vocabulary_):,} single words → {len(b22.vocabulary_):,} with word pairs",
    )
    # 9. Sublinear term frequency
    rep = [t for t in texts if max(pd.Series(re.findall(WORD, t.lower())).value_counts(), default=1) >= 3]
    ex = _first(tr, r"(?i)\bhotel\b.*\bhotel\b.*\bhotel\b", 160)
    n = len(re.findall(r"(?i)\bhotel\b", ex.user))
    add(
        "Sublinear term frequency",
        "Replace a raw count tf by 1 + ln(tf)",
        "Repeating a word ('hotel … hotel … hotel') adds less new evidence each time; long turns should not dominate.",
        f"{ex.dialogue_id} / {ex.turn_id}",
        f"{ex.user}  [tf('hotel') = {n}]",
        f"weight before IDF and normalisation = 1 + ln({n}) = {1+np.log(n):.2f}",
        f"{len(rep)/len(texts):.1%} of training inputs repeat some word at least three times",
    )
    steps = pd.DataFrame(rows)
    steps.to_csv(OUT / "preprocessing_steps.csv", index=False)
    return steps


def preprocessing_dev_checks(train, dev, cfg):
    """Refit the selected LR_context with one preprocessing choice changed at a time; score on development data only."""
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    lr = cfg["LR_context"]
    cw = None if lr["class_weight"] == "none" else lr["class_weight"]

    def run(name, change, text=features, **tfidf):
        args = dict(ngram_range=(1, lr["ngram"]), min_df=lr["min_df"], sublinear_tf=True, token_pattern=WORD)
        args.update(tfidf)
        model = Pipeline(
            [
                ("tfidf", TfidfVectorizer(**args)),
                (
                    "classifier",
                    LogisticRegression(C=lr["C"], class_weight=cw, max_iter=2000, random_state=SEED),
                ),
            ]
        )
        model.fit(text(train), train.gold)
        score = scores(dev.gold, model.predict(text(dev)))[0]["macro_f1"]
        return dict(
            variant=name,
            change=change,
            dev_macro_f1=score,
            features=len(model.named_steps["tfidf"].vocabulary_),
        )
    plain = lambda frame: (frame.system + " " + frame.user).tolist()
    rows = [
        run("Project pipeline (selected LR_context)", "reference"),
        run("Original case kept", "lowercase=False", lowercase=False),
        run(
            "scikit-learn default token pattern",
            "drops 1-character words, splits apostrophes",
            token_pattern=DEFAULT_TOKENS,
        ),
        run("English stop-word removal", "scikit-learn stop-word list", stop_words=list(ENGLISH_STOP_WORDS)),
        run("Porter stemming", "nltk PorterStemmer", tokenizer=_stem_tokens, token_pattern=None),
        run("Raw term frequency", "sublinear_tf=False", sublinear_tf=False),
        run("No speaker words", "drop 'assistant'/'customer' markers", text=plain),
    ]
    out = pd.DataFrame(rows)
    out["change_pp"] = (out.dev_macro_f1 - out.dev_macro_f1.iloc[0]) * 100
    trials = pd.read_csv(OUT / "trials.csv")
    own = trials[trials.model.eq("LR_context")]
    for col, val, label in (
        ("min_df", 1, "min_df = 1 (best grid setting)"), ("ngram", 1, "Single words only (best grid setting)")
    ):
        best = own[own[col].eq(val)].dev_macro_f1.max()
        out.loc[len(out)] = dict(
            variant=label,
            change="from the validation grid (Table A1)",
            dev_macro_f1=best,
            features=np.nan,
            change_pp=(best - out.dev_macro_f1.iloc[0]) * 100,
        )
    out.to_csv(OUT / "preprocessing_dev_checks.csv", index=False)
    return out


def bert_preprocessing(tok, train, train_cut, dev_cut):
    """Show DistilBERT's own preprocessing (WordPiece, special tokens, length budget) for one example and for the training split."""
    ex = train[
        train.user.str.contains(r"(?i)guesthouse") & train.user.str.len().le(90) & train.system.ne("")
    ].iloc[0]
    ids = tok.build_inputs_with_special_tokens(
        tok(ex.system, add_special_tokens=False)["input_ids"],
        tok(ex.user, add_special_tokens=False)["input_ids"],
    )
    lengths = [
        len(tok.build_inputs_with_special_tokens(s, u))
        for s, u in zip(
            tok(train.system.tolist(), add_special_tokens=False)["input_ids"],
            tok(train.user.tolist(), add_special_tokens=False)["input_ids"],
        )
    ]
    info = dict(
        dialogue_id=ex.dialogue_id,
        turn_id=ex.turn_id,
        before=f"SYSTEM: {ex.system} | USER: {ex.user}",
        after=" ".join(tok.convert_ids_to_tokens(ids)),
        n_tokens=len(ids),
        train_length_median=float(np.median(lengths)),
        train_length_p95=float(np.percentile(lengths, 95)),
        train_length_max=int(max(lengths)),
        over_128=int(sum(l > 128 for l in lengths)),
        train_truncation=train_cut,
        dev_truncation=dev_cut,
    )
    write_json("bert_preprocessing.json", info)
    return info
