"""Stream the official CMU GeoText archive into a reproducible 5,000-tweet sample.

Requires langdetect and matplotlib (available in the project venv). Downloads
the archive and Census state KML if absent; removes both after success.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import random
import re
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path
from tarfile import open as tar_open
from xml.etree import ElementTree as ET

from langdetect import DetectorFactory, detect_langs
from langdetect.lang_detect_exception import LangDetectException
from matplotlib.path import Path as PolygonPath

HERE = Path(__file__).resolve().parent
ARCHIVE_URL = "https://www.cs.cmu.edu/~ark/GeoText/GeoText.2010-10-12.tgz"
BOUNDARY_URL = "https://www2.census.gov/geo/tiger/GENZ2023/kml/cb_2023_us_state_500k.zip"
ARCHIVE = HERE / "GeoText.2010-10-12.tgz"
BOUNDARY = HERE / "cb_2023_us_state_500k.zip"
CLASSES = ("Original", "NoHide", "Hide", "HideSmart")
STATE_CODES = set("AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC".split())
RETWEET = re.compile(r"^\s*(?:RT\s+@|retweet\s+@|via\s+@)", re.I)
URL = re.compile(r"(?:https?://|www\.|\b[a-z0-9-]+\.(?:com|net|org|info|biz)/)", re.I)
PROMO = re.compile(r"\b(?:buy now|click here|free followers|follow me|follow back|make money fast|limited time offer|discount code|check out my (?:site|blog|store))\b", re.I)
WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
MENTION = re.compile(r"@USER_[A-Za-z0-9]+")
HASHTAG = re.compile(r"#[A-Za-z0-9_]+")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def state_polygons(path):
    with zipfile.ZipFile(path) as archive:
        root = ET.fromstring(archive.read("cb_2023_us_state_500k.kml"))
    ns = {"k": "http://www.opengis.net/kml/2.2"}
    polygons = []
    states = set()
    for mark in root.findall(".//k:Placemark", ns):
        description = mark.findtext("k:description", default="", namespaces=ns)
        match = re.search(r"<th>STUSPS</th>\s*<td>([A-Z]{2})</td>", description)
        if not match or match.group(1) not in STATE_CODES:
            continue
        states.add(match.group(1))
        for polygon in mark.findall(".//k:Polygon", ns):
            outer = polygon.findtext("k:outerBoundaryIs/k:LinearRing/k:coordinates", namespaces=ns)
            if not outer:
                continue
            xy = [tuple(map(float, token.split(",")[:2])) for token in outer.split()]
            xs, ys = zip(*xy)
            holes = []
            for ring in polygon.findall("k:innerBoundaryIs/k:LinearRing/k:coordinates", ns):
                holes.append(PolygonPath([tuple(map(float, token.split(",")[:2]))
                                          for token in ring.text.split()]))
            polygons.append((match.group(1), (min(xs), min(ys), max(xs), max(ys)), PolygonPath(xy), holes))
    if states != STATE_CODES:
        raise ValueError(f"Unexpected state boundary coverage: {STATE_CODES - states}")
    return polygons


def in_us(lon, lat, polygons):
    for state, (left, bottom, right, top), outer, holes in polygons:
        if left <= lon <= right and bottom <= lat <= top and outer.contains_point((lon, lat)):
            if not any(hole.contains_point((lon, lat)) for hole in holes):
                return state
    return None


def normalized(text):
    return re.sub(r"\s+", " ", html.unescape(text)).strip().casefold()


def spam_reason(text):
    if RETWEET.search(text):
        return "retweet"
    if PROMO.search(text) or len(URL.findall(text)) >= 2:
        return "obvious_promotion"
    if len(HASHTAG.findall(text)) >= 4 or len(MENTION.findall(text)) >= 5:
        return "hashtag_or_mention_burst"
    words = WORD.findall(text)
    if len(words) < 4 or sum(map(len, words)) < 15:
        return "too_little_language_evidence"
    if len(words) >= 8 and len({word.lower() for word in words}) <= 3:
        return "repetitive_text"
    return None


def english_probability(text):
    # Remove anonymized handles and URLs, which can dominate short-post detection.
    test = MENTION.sub(" ", URL.sub(" ", text))
    test = HASHTAG.sub(lambda match: match.group()[1:], test)
    try:
        scores = detect_langs(test)
    except LangDetectException:
        return 0.0
    return float(scores[0].prob) if scores[0].lang == "en" else 0.0


def make_sample(seed, count):
    DetectorFactory.seed = seed
    rng = random.Random(seed)
    polygons = state_polygons(BOUNDARY)
    counters = Counter()
    seen = set()
    user_state = {}
    coordinate_state = {}
    candidates = []
    candidate_count = 20000

    def state_at(lon, lat):
        key = (lon, lat)
        if key not in coordinate_state:
            coordinate_state[key] = in_us(lon, lat, polygons)
        return coordinate_state[key]

    with tar_open(ARCHIVE, "r:gz") as archive:
        member = archive.extractfile("GeoText.2010-10-12/full_text.txt")
        if member is None:
            raise FileNotFoundError("full_text.txt missing from archive")
        for line_number, raw in enumerate(member, 1):
            counters["source_rows"] += 1
            columns = raw.decode("utf-8", errors="replace").rstrip("\r\n").split("\t", 5)
            if len(columns) != 6:
                counters["malformed"] += 1
                continue
            user, timestamp, _location, lat_raw, lon_raw, text = columns
            try:
                lat, lon = float(lat_raw), float(lon_raw)
            except ValueError:
                counters["missing_coordinates"] += 1
                continue
            if user not in user_state:
                user_state[user] = state_at(lon, lat)
            state = user_state[user]
            if state is None or state_at(lon, lat) is None:
                counters["outside_us"] += 1
                continue
            reason = spam_reason(text)
            if reason:
                counters[reason] += 1
                continue
            key = normalized(text)
            if key in seen:
                counters["duplicate"] += 1
                continue
            seen.add(key)
            counters["prefilter_eligible"] += 1
            row = {"source_line": line_number, "account_id": user, "timestamp": timestamp,
                   "latitude": lat, "longitude": lon, "state_code": state,
                   "text": html.unescape(text)}
            if len(candidates) < candidate_count:
                candidates.append(row)
            else:
                position = rng.randrange(counters["prefilter_eligible"])
                if position < candidate_count:
                    candidates[position] = row
    counters["language_candidates"] = len(candidates)
    sample = []
    for row in candidates:
        probability = english_probability(row["text"])
        if probability < .90:
            counters["candidate_not_confident_english"] += 1
            continue
        row["english_probability"] = probability
        sample.append(row)
    counters["candidate_confident_english"] = len(sample)
    if len(sample) < count:
        raise RuntimeError(f"Only {len(sample)} confident English rows in candidate reservoir; increase candidate_count")
    rng.shuffle(sample)
    sample = sample[:count]
    for index, row in enumerate(sample, 1):
        row["sample_index"] = index
        row["experiment_partition"] = "inference_1000" if index <= 1000 else "reserved_4000"
    return sample, counters


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    HERE.mkdir(parents=True, exist_ok=True)
    sample_path = HERE / "geotext_sample_5000.jsonl"
    if sample_path.exists():
        raise FileExistsError(f"Sample already exists; refusing to overwrite: {sample_path}")
    if not ARCHIVE.exists():
        urllib.request.urlretrieve(ARCHIVE_URL, ARCHIVE)
    if not BOUNDARY.exists():
        urllib.request.urlretrieve(BOUNDARY_URL, BOUNDARY)
    archive_hash, boundary_hash = sha256(ARCHIVE), sha256(BOUNDARY)
    sample, counters = make_sample(args.seed, 5000)
    with sample_path.open("w", encoding="utf-8") as stream:
        for row in sample:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {"seed": args.seed, "sample_size": len(sample), "first_partition": 1000,
              "reserved_partition": 4000, "source_url": ARCHIVE_URL, "source_sha256": archive_hash,
              "boundary_url": BOUNDARY_URL, "boundary_sha256": boundary_hash,
              "english_rule": "langdetect top language en with probability >= 0.90 after removing handles and URLs",
              "geography_rule": "first account coordinate and current message coordinate inside a Census 2023 state/DC polygon",
              "sampling_rule": "uniform reservoir of 20,000 geography/spam/duplicate-filtered texts; English filter; seeded shuffle and first 5,000. Conditional on at least 5,000 English rows, selection is uniform over all English-eligible texts.",
              "counts": dict(counters), "unique_sample_accounts": len({row["account_id"] for row in sample})}
    (HERE / "selection_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    ARCHIVE.unlink()
    BOUNDARY.unlink()
    print(f"Saved {len(sample)} tweets from {counters['candidate_confident_english']} confident English candidates to {sample_path}")
    print("Removed source archive and temporary Census boundary download")


if __name__ == "__main__":
    main()
