"""Sample 5,000 U.S. election tweets using small byte ranges, not full CSV downloads."""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import io
import json
import random
import re
import struct
import zlib
from collections import Counter
from pathlib import Path

import requests
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.datasets.types.dataset_api_service import ApiDownloadDatasetRequest
from langdetect import DetectorFactory, detect_langs
from langdetect.lang_detect_exception import LangDetectException

HERE = Path(__file__).resolve().parent
DATASET = "manchunhui/us-election-2020-tweets"
VERSION = 19
FILES = ("hashtag_joebiden.csv", "hashtag_donaldtrump.csv")
RANGE_BYTES = 8 * 1024 * 1024
SEED = 42
SAMPLE_PER_FILE = 2500
CANDIDATE_LIMIT = 9000
STATES = set("AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC".split())
KNOWN_ACCOUNTS = set("joebiden kamalaharris realdonaldtrump potus whitehouse gop dnc teamtrump trumpwarroom bidenhq bidenharris nytimes washingtonpost cnn foxnews foxbusiness abcnews nbcnews cbsnews reuters ap associatedpress wsj bbcnews bbcworld politico thehill npr pbsnewshour latimes bloomberg huffpost msnbc cspan usatoday".split())
OFFICIAL = re.compile(r"\b(?:official (?:campaign|account)|campaign (?:account|team|staff)|candidate for|senator|congress(?:man|woman|person)|governor|mayor|news (?:network|channel|organization|outlet)|media company|breaking news)\b", re.I)
ACCOUNT_NAME = re.compile(r"\b(?:news|newspaper|media|campaign|press|daily|times|herald|tribune)\b", re.I)
POLITICIAN_NAME = re.compile(r"\b(?:Joe Biden|Donald Trump|Kamala Harris|Mike Pence|Barack Obama|Hillary Clinton|Nancy Pelosi|Mitch McConnell|Bernie Sanders|Elizabeth Warren)\b", re.I)
RETWEET = re.compile(r"^\s*(?:RT\s+@|retweet\s+@|via\s+@)", re.I)
AUTOMATION = re.compile(r"(?:dlvr\.it|ifttt|hootsuite|buffer|socialflow|zapier|wordpress|bot)", re.I)
PROMO = re.compile(r"\b(?:buy now|click here|free followers|follow me|follow back|make money fast|limited time offer|discount code)\b", re.I)
URL = re.compile(r"https?://\S+|www\.\S+", re.I)
MENTION = re.compile(r"@[A-Za-z0-9_]+")
HASHTAG = re.compile(r"#[A-Za-z0-9_]+")
WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


def partial_csv(api, filename):
    with api.build_kaggle_client() as client:
        request = ApiDownloadDatasetRequest()
        request.owner_slug = "manchunhui"
        request.dataset_slug = "us-election-2020-tweets"
        request.dataset_version_number = VERSION
        request.file_name = filename
        response = client.datasets.dataset_api_client.download_dataset(request)
    with requests.get(response.request.url, headers={"Range": f"bytes=0-{RANGE_BYTES - 1}"},
                      timeout=60) as transfer:
        transfer.raise_for_status()
        if transfer.status_code != 206 or not transfer.headers.get("Content-Range", "").startswith("bytes 0-"):
            raise RuntimeError(f"Server did not honor partial download for {filename}")
        compressed = transfer.content
        content_range = transfer.headers["Content-Range"]
    if compressed[:4] != b"PK\x03\x04" or struct.unpack_from("<H", compressed, 8)[0] != 8:
        raise RuntimeError(f"Expected a deflated ZIP member for {filename}")
    name_length, extra_length = struct.unpack_from("<HH", compressed, 26)
    member_name = compressed[30:30 + name_length].decode("utf-8")
    if member_name != filename:
        raise RuntimeError(f"Unexpected ZIP member {member_name}")
    offset = 30 + name_length + extra_length
    decoded = zlib.decompressobj(-15).decompress(compressed[offset:]).decode("utf-8-sig", errors="replace")
    reader = csv.DictReader(io.StringIO(decoded, newline=""))
    required = {"created_at", "tweet_id", "tweet", "user_screen_name", "user_name",
                "user_description", "source", "country", "state_code", "lat", "long"}
    if not required.issubset(reader.fieldnames or []):
        raise ValueError(f"Missing expected CSV columns in {filename}")
    return reader, {"requested_bytes": RANGE_BYTES, "received_bytes": len(compressed),
                    "content_range": content_range,
                    "partial_zip_sha256": hashlib.sha256(compressed).hexdigest()}


def normalized(text):
    return re.sub(r"\s+", " ", html.unescape(text)).strip().casefold()


def rejection_reason(row):
    if row.get("country") != "United States of America" or row.get("state_code") not in STATES:
        return "not_us_location"
    try:
        float(row["lat"]); float(row["long"])
    except (ValueError, TypeError):
        return "missing_coordinates"
    handle = (row.get("user_screen_name") or "").lower().lstrip("@")
    name = row.get("user_name") or ""
    description = row.get("user_description") or ""
    if not handle:
        return "missing_user"
    if (handle in KNOWN_ACCOUNTS or any(word in handle for word in
            ("news", "media", "campaign", "warroom", "press")) or
            ACCOUNT_NAME.search(name) or POLITICIAN_NAME.search(name) or
            OFFICIAL.search(name) or OFFICIAL.search(description)):
        return "politician_news_campaign_account"
    if AUTOMATION.search(handle) or AUTOMATION.search(row.get("source") or ""):
        return "automated_source_or_account"
    text = row.get("tweet") or ""
    if RETWEET.search(text):
        return "retweet"
    if PROMO.search(text) or len(URL.findall(text)) >= 2:
        return "promotional_or_link_burst"
    if len(HASHTAG.findall(text)) >= 5 or len(MENTION.findall(text)) >= 5:
        return "hashtag_or_mention_burst"
    words = WORD.findall(text)
    if len(words) < 4 or sum(map(len, words)) < 15:
        return "too_little_language_evidence"
    if len(words) >= 8 and len({word.lower() for word in words}) <= 3:
        return "repetitive_text"
    return None


def english_probability(text):
    cleaned = MENTION.sub(" ", URL.sub(" ", text))
    cleaned = HASHTAG.sub(lambda match: match.group()[1:], cleaned)
    try:
        top = detect_langs(cleaned)[0]
    except LangDetectException:
        return 0.0
    return float(top.prob) if top.lang == "en" else 0.0


def sample(seed):
    DetectorFactory.seed = seed
    api = KaggleApi()
    api.authenticate()
    seen_ids, seen_text = set(), set()
    chosen = []
    reports = {}
    for filename in FILES:
        reader, transfer = partial_csv(api, filename)
        rng = random.Random(f"{seed}:{filename}")
        candidates = []
        counts = Counter()
        for row in reader:
            counts["scanned_rows"] += 1
            if any(row.get(field) is None for field in ("tweet", "user_screen_name", "country")):
                counts["truncated_or_missing_fields"] += 1
                continue
            reason = rejection_reason(row)
            if reason:
                counts[reason] += 1
                continue
            text_key = normalized(row["tweet"])
            id_key = row.get("tweet_id", "")
            if text_key in seen_text or (id_key and id_key in seen_ids):
                counts["duplicate"] += 1
                continue
            seen_text.add(text_key)
            if id_key:
                seen_ids.add(id_key)
            counts["prefilter_eligible"] += 1
            item = {"source_file": filename, "source_row": counts["scanned_rows"],
                    "source_tweet_id_as_published": id_key,
                    "account_id": hashlib.sha256(row["user_screen_name"].strip().casefold().encode()).hexdigest()[:20],
                    "timestamp": row["created_at"], "state_code": row["state_code"],
                    "latitude": float(row["lat"]), "longitude": float(row["long"]),
                    "text": html.unescape(row["tweet"])}
            if len(candidates) < CANDIDATE_LIMIT:
                candidates.append(item)
            else:
                index = rng.randrange(counts["prefilter_eligible"])
                if index < CANDIDATE_LIMIT:
                    candidates[index] = item
        counts["language_candidates"] = len(candidates)
        english = []
        for item in candidates:
            probability = english_probability(item["text"])
            if probability >= .90:
                item["english_probability"] = probability
                english.append(item)
            else:
                counts["candidate_not_confident_english"] += 1
        rng.shuffle(english)
        per_user = Counter()
        selected = []
        for item in english:
            if per_user[item["account_id"]] >= 5:
                counts["excess_account_posts"] += 1
                continue
            selected.append(item)
            per_user[item["account_id"]] += 1
            if len(selected) == SAMPLE_PER_FILE:
                break
        if len(selected) != SAMPLE_PER_FILE:
            raise RuntimeError(f"Only {len(selected)} eligible English tweets from {filename}")
        counts["candidate_confident_english"] = len(english)
        transfer["counts"] = dict(counts)
        transfer["sampled_rows"] = len(selected)
        reports[filename] = transfer
        chosen.extend(selected)
    random.Random(seed).shuffle(chosen)
    if len(chosen) != 5000 or len({item["account_id"] for item in chosen}) < 1000:
        raise RuntimeError("Sample does not meet 5,000 tweets / 1,000 accounts")
    if len({normalized(item["text"]) for item in chosen}) != 5000:
        raise RuntimeError("Duplicate text in final sample")
    for index, item in enumerate(chosen, 1):
        item["sample_index"] = index
        item["experiment_partition"] = "inference_1000" if index <= 1000 else "reserved_4000"
    return chosen, reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    destination = HERE / "election2020_sample_5000.jsonl"
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite {destination}")
    rows, files = sample(args.seed)
    with destination.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {"source": f"https://www.kaggle.com/datasets/{DATASET}", "version": VERSION,
              "seed": args.seed, "sample_size": len(rows),
              "unique_accounts": len({row["account_id"] for row in rows}),
              "sampling": "First 8 MiB of each separately compressed CSV; 9,000-row postfilter reservoir per file; English probability >=0.90; 2,500 tweets per file; max 5 per account; final seeded shuffle.",
              "filters": "U.S. country and state code with coordinates; exclude identifiable politicians, news and campaign accounts, retweets, duplicates, automated sources/accounts, obvious spam, and non-English text.",
              "limitations": "No verified-account field exists, so exclusions are heuristic. CSV tweet/user IDs were published as floating-point strings and may have lost precision. Sampling is from partial file prefixes, not uniform over the full Kaggle dataset.",
              "files": files}
    (HERE / "election2020_selection_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(rows)} tweets from {report['unique_accounts']} accounts to {destination}")


if __name__ == "__main__":
    main()
