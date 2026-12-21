"""Audit text overlap and train feature-only five-class leakage baselines."""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("five_class_runner", HERE / "train_evaluate_five_class.py")
five = importlib.util.module_from_spec(spec)
spec.loader.exec_module(five)


def normalized(text):
    return re.sub(r"\s+", " ", text.casefold()).strip()


def trigrams(text):
    words = re.findall(r"[a-z0-9]+", normalized(text))
    return {" ".join(words[i:i + 3]) for i in range(len(words) - 2)}


URL = re.compile(r"https?://\S+|www\.\S+", re.I)
MENTION = re.compile(r"(?<!\w)@[A-Za-z0-9_]+")
HASHTAG = re.compile(r"(?<!\w)#[A-Za-z0-9_]+")
WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
ENTITY = re.compile(r"\b[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,}){1,3}\b")


def length_features(text):
    words = WORD.findall(text)
    return {"characters": len(text), "words": len(words),
            "average_word_length": sum(map(len, words)) / max(len(words), 1),
            "sentences": max(1, len(re.findall(r"[.!?]+(?=\s|$)", text)))}


def formatting_features(text):
    letters = [char for char in text if char.isalpha()]
    words = WORD.findall(text)
    features = {f"punctuation_{name}": text.count(symbol) for name, symbol in
                (("period", "."), ("comma", ","), ("exclamation", "!"),
                 ("question", "?"), ("colon", ":"), ("semicolon", ";"),
                 ("quote", '"'), ("apostrophe", "'"), ("dash", "-"),
                 ("parenthesis", "("))}
    features.update({"uppercase_letters": sum(char.isupper() for char in letters),
                     "uppercase_ratio": sum(char.isupper() for char in letters) / max(len(letters), 1),
                     "all_caps_words": sum(len(word) > 1 and word.isupper() for word in words),
                     "hashtags": len(HASHTAG.findall(text)),
                     "mentions": len(MENTION.findall(text)),
                     "urls": len(URL.findall(text)),
                     "emojis": sum(0x1F000 <= ord(char) <= 0x1FAFF or
                                   0x2600 <= ord(char) <= 0x27BF for char in text),
                     "digits": sum(char.isdigit() for char in text),
                     "spaces": text.count(" "), "newlines": text.count("\n"),
                     "tabs": text.count("\t"),
                     "repeated_whitespace": len(re.findall(r"\s{2,}", text)),
                     "leading_or_trailing_whitespace": int(text != text.strip())})
    return features


def topic_text(text):
    """Retain content words and heuristic multiword names; discard surface markers."""
    without_markers = HASHTAG.sub(" ", MENTION.sub(" ", URL.sub(" ", text)))
    names = ["entity_" + match.group().casefold().replace(" ", "_")
             for match in ENTITY.finditer(without_markers)
             if match.start() > 0 and without_markers[match.start() - 1] not in ".!?\n"]
    words = re.findall(r"\b[a-z]{3,}\b", without_markers.casefold())
    return " ".join(words + names)


def top_coefficients(model, feature_names, limit=10):
    names = np.asarray(feature_names)
    return {five.CLASSES[int(label)]: {
        direction: [{"feature": str(names[index]),
                     "coefficient": float(model.coef_[position, index])}
                    for index in indices]
        for direction, indices in (
            ("positive", np.argsort(model.coef_[position])[-limit:][::-1]),
            ("negative", np.argsort(model.coef_[position])[:limit]))}
        for position, label in enumerate(model.classes_)}


def fit_baselines(frames, seed, smoke):
    train, test = frames["train"], frames["test"]
    if smoke:
        train = train.groupby("label4", group_keys=False).sample(n=100, random_state=seed)
        test = test.groupby("label4", group_keys=False).sample(n=40, random_state=seed)
    train_text, test_text = train.text.tolist(), test.text.tolist()
    y_train, y_test = train.label4.to_numpy(), test.label4.to_numpy()
    results = {}

    def evaluate(name, x_train, x_test, names):
        print(f"Fitting {name} baseline...", flush=True)
        model = LogisticRegression(max_iter=1000, class_weight="balanced")
        model.fit(x_train, y_train)
        predicted = model.predict(x_test)
        result = {"accuracy": float(accuracy_score(y_test, predicted)),
                  "macro_f1": float(f1_score(y_test, predicted, average="macro")),
                  "classification_report": classification_report(
                      y_test, predicted, labels=list(range(5)), target_names=five.CLASSES,
                      output_dict=True, zero_division=0),
                  "top_features_by_class": top_coefficients(model, names)}
        results[name] = result
        print(f"  accuracy={result['accuracy']:.4f} macro_F1={result['macro_f1']:.4f}", flush=True)

    def numeric(kind):
        build = length_features if kind == "length" else formatting_features
        vectorizer = DictVectorizer()
        x_train = vectorizer.fit_transform([build(text) for text in train_text]).toarray()
        x_test = vectorizer.transform([build(text) for text in test_text]).toarray()
        scaler = StandardScaler()
        return scaler.fit_transform(x_train), scaler.transform(x_test), vectorizer.get_feature_names_out()

    length_train, length_test, length_names = numeric("length")
    format_train, format_test, format_names = numeric("formatting")
    evaluate("length", length_train, length_test, length_names)
    evaluate("formatting", format_train, format_test, format_names)
    evaluate("combined_metadata", np.hstack([length_train, format_train]),
             np.hstack([length_test, format_test]),
             np.r_["length:" + length_names, "formatting:" + format_names])

    word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000,
                           sublinear_tf=True, strip_accents="unicode")
    char = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2,
                           max_features=30000, sublinear_tf=True)
    word_train, word_test = word.fit_transform(train_text), word.transform(test_text)
    char_train, char_test = char.fit_transform(train_text), char.transform(test_text)
    evaluate("vocabulary_word_and_character_tfidf",
             hstack([word_train, char_train]).tocsr(), hstack([word_test, char_test]).tocsr(),
             np.r_["word:" + word.get_feature_names_out(), "char:" + char.get_feature_names_out()])

    topic = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000,
                            stop_words="english", sublinear_tf=True,
                            token_pattern=r"(?u)\b[a-z_]{3,}\b")
    topic_train = topic.fit_transform([topic_text(text) for text in train_text])
    topic_test = topic.transform([topic_text(text) for text in test_text])
    evaluate("topic_words_and_heuristic_entities", topic_train, topic_test,
             topic.get_feature_names_out())
    return {"train_rows": len(train), "test_rows": len(test),
            "train_class_counts": {five.CLASSES[int(label)]: int(count) for label, count in
                                   train.label4.value_counts().items()},
            "test_class_counts": {five.CLASSES[int(label)]: int(count) for label, count in
                                  test.label4.value_counts().items()},
            "majority_class_test_accuracy": float(test.label4.value_counts().max() / len(test)),
            "models": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=.88)
    parser.add_argument("--smoke", action="store_true",
                        help="Fit each baseline on 100 train and 40 test rows per class")
    parser.add_argument("--report", type=Path,
                        help="Output JSON path (default: leakage_baselines_report.json)")
    args = parser.parse_args()
    if not 0 < args.threshold <= 1:
        parser.error("--threshold must be in (0, 1]")

    frames, synthetic_hash, authentic_hash = five.load_data(args.seed)
    generated = [row for frame in frames.values() for row in
                 frame.loc[frame.source.ne("Election2020")].itertuples(index=False)]
    authentic = [row for frame in frames.values() for row in
                 frame.loc[frame.source.eq("Election2020")].itertuples(index=False)]
    postings = defaultdict(set)
    exact = defaultdict(list)
    norms = []
    for index, row in enumerate(generated):
        norm = normalized(row.text)
        norms.append(norm)
        exact[norm].append(index)
        for gram in trigrams(row.text):
            postings[gram].add(index)

    counts = Counter()
    examples = []
    for row in authentic:
        key = normalized(row.text)
        exact_ids = exact.get(key, [])
        if exact_ids:
            counts["exact_authentic_rows"] += 1
            counts["exact_pairs"] += len(exact_ids)
            if len(examples) < 10:
                examples.append(("exact", row.sample_index, generated[exact_ids[0]].tweet_id,
                                 generated[exact_ids[0]].source, 1.0))
            continue
        candidates = set()
        for gram in trigrams(row.text):
            candidates.update(postings[gram])
        near = []
        for index in candidates:
            other = norms[index]
            if 2 * min(len(key), len(other)) / max(len(key) + len(other), 1) < args.threshold:
                continue
            score = SequenceMatcher(None, key, other).ratio()
            if score >= args.threshold:
                near.append((score, index))
        if near:
            counts["near_authentic_rows"] += 1
            counts["near_pairs"] += len(near)
            score, index = max(near)
            if len(examples) < 10:
                examples.append(("near", row.sample_index, generated[index].tweet_id,
                                 generated[index].source, score))

    print(f"Compared {len(authentic)} election tweets with {len(generated)} generated tweets across train/validation/test")
    print(f"Exact overlap: {counts['exact_authentic_rows']} election tweets ({counts['exact_pairs']} pairs)")
    print(f"Near overlap (3-word candidate + character similarity >= {args.threshold}): "
          f"{counts['near_authentic_rows']} election tweets ({counts['near_pairs']} pairs)")
    for kind, sample_index, generated_id, source, score in examples:
        print(f"  {kind}: election sample {sample_index} vs {source} {generated_id}; similarity {score:.3f}")
    if counts["exact_authentic_rows"] or counts["near_authentic_rows"]:
        print("Text overlap found; resolve before trusting held-out classifier results.")
        raise SystemExit(1)
    baseline = fit_baselines(frames, args.seed, args.smoke)
    report = {"seed": args.seed, "smoke": args.smoke,
              "synthetic_input_hash": synthetic_hash, "authentic_input_sha256": authentic_hash,
              "cleaning_sha256": five.sha256(HERE / "text_cleaning.py"),
              "overlap": dict(counts), "near_similarity_threshold": args.threshold,
              "split_rule": "Existing account/task-family separated train and test splits",
              "topic_method": "Lowercase alphabetic content words after stripping URLs, hashtags, mentions, digits, and punctuation; English stop words removed; heuristic multiword proper names added. This is a proxy for topic, not named-entity recognition.",
              "interpretation": "Held-out predictive accuracy measures shortcut signals. High scores do not prove text copying, human authorship, or model accuracy on other datasets.",
              **baseline}
    output = args.report or HERE / ("leakage_baselines_smoke_report.json" if args.smoke
                                    else "leakage_baselines_report.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved report: {output}")


if __name__ == "__main__":
    main()
