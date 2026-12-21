"""Uniform tweet text cleaning for the five-class experiment."""
from __future__ import annotations

import html
import re

URL = re.compile(r"(?i)\b(?:https?://|www\.)\S+")
MENTION = re.compile(r"(?<!\w)@[A-Za-z0-9_]+")
HASHTAG_MARK = re.compile(r"(?<!\w)#+(?=\w)")
RETWEET = re.compile(r"^\s*(?:RT|retweet|via)\s+@[A-Za-z0-9_]+\s*:? ?", re.I)
WHITESPACE = re.compile(r"\s+")


def is_retweet(text: str) -> bool:
    return bool(RETWEET.match(html.unescape(text)))


def clean_text(text: str) -> str:
    text = html.unescape(text)
    text = RETWEET.sub("", text)
    text = URL.sub(" ", text)
    text = MENTION.sub(" ", text)
    text = HASHTAG_MARK.sub("", text)
    return WHITESPACE.sub(" ", text).strip()
