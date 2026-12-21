"""Explicit style, vocabulary, and dependency feature families."""
from __future__ import annotations

import re
from collections import Counter

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer

FUNCTION_WORDS = frozenset("a an the and or but if then that this those these i you he she we they it is are was were be been have has had do does did to of in on at for from with as by about not no so very just really can could would should will may my your our their his her its me him them us".split())


def mask_content(text, nlp):
    doc = nlp(text)
    return mask_doc(doc)


def mask_doc(doc):
    return " ".join("CONTENT" if t.pos_ in {"NOUN", "PROPN", "VERB", "ADJ", "ADV", "NUM"} else t.text
                    for t in doc)


def style_dict(doc):
    tokens = [t for t in doc if not t.is_space]
    words = [t for t in tokens if not t.is_punct]
    out = Counter()
    for t in tokens:
        if t.is_punct:
            out[f"punct:{t.text}"] += 1
        if t.lower_ in FUNCTION_WORDS:
            out[f"function:{t.lower_}"] += 1
    scale = max(len(words), 1)
    out = {k: v / scale for k, v in out.items()}
    out.update({"length:chars": len(doc.text), "length:words": len(words),
                "format:hashtags": doc.text.count("#"), "format:mentions": doc.text.count("@"),
                "format:urls": len(re.findall(r"https?://\S+", doc.text)),
                "format:newlines": doc.text.count("\n")})
    return out


def dependency_dict(doc):
    out = Counter(style_dict(doc))
    tokens = [t for t in doc if not t.is_space]
    for t in tokens:
        out[f"pos:{t.pos_}"] += 1
        if t.head != t:
            direction = "L" if t.i < t.head.i else "R"
            out[f"dep:{t.head.pos_}>{t.dep_}>{t.pos_}:{direction}"] += 1
            out[f"dep_distance:{min(abs(t.i-t.head.i),10)}:{direction}"] += 1
    scale = max(len(tokens), 1)
    return {k: (v / scale if k.startswith(("dep:", "dep_distance:", "pos:")) else v)
            for k, v in out.items()}


def pos_ngrams(doc, lo=2, hi=5):
    tags = [t.pos_ for t in doc if not t.is_space]
    return " ".join("~".join(tags[i:i+n]) for n in range(lo, hi+1)
                    for i in range(max(0, len(tags)-n+1)))


class FeatureBuilder:
    def __init__(self, kind, nlp=None):
        self.kind, self.nlp = kind, nlp
        self.vectorizer = None

    def _corpus(self, texts):
        if self.kind == "char": return texts
        if self.kind == "word": return texts
        # Keep only the compact features. Retaining all spaCy Doc objects for the
        # full corpus can exhaust memory on a 16 GB machine.
        docs = self.nlp.pipe(texts, batch_size=32)
        if self.kind == "pos": return [pos_ngrams(d) for d in docs]
        if self.kind == "masked": return [mask_doc(d) for d in docs]
        return [dependency_dict(d) if self.kind == "dependency" else
                {k: v for k, v in style_dict(d).items() if k.startswith("function:")} for d in docs]

    def fit_transform(self, texts):
        corpus = self._corpus(list(texts))
        if self.kind in {"dependency", "function"}:
            self.vectorizer = DictVectorizer(sparse=True)
        else:
            kwargs = {"char": dict(analyzer="char", ngram_range=(2, 7), max_features=100000),
                      "word": dict(analyzer="word", ngram_range=(1, 3), max_features=100000),
                      "pos": dict(analyzer="word", tokenizer=str.split, token_pattern=None, lowercase=False,
                                  ngram_range=(1, 1), max_features=30000),
                      "masked": dict(analyzer="word", ngram_range=(1, 3), max_features=50000)}[self.kind]
            self.vectorizer = TfidfVectorizer(min_df=2, sublinear_tf=True, **kwargs)
        return self.vectorizer.fit_transform(corpus)

    def transform(self, texts):
        return self.vectorizer.transform(self._corpus(list(texts)))


def load_spacy():
    try:
        import spacy
        nlp = spacy.load("en_core_web_sm", disable=["ner"])
        if not nlp.has_pipe("parser"):
            raise ValueError("spaCy English dependency parser is required")
        return nlp
    except (ImportError, OSError) as exc:
        raise RuntimeError("Install spaCy and en_core_web_sm; see README setup commands") from exc
