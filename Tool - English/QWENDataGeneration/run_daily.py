"""Run the three resumable V2 API generators once each, in sequence."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import key_store
import language_evaluation

ROOT = Path(__file__).resolve().parent
GENERATORS = {
    "groq": ROOT / "Groq" / "PromptDiversityV2" / "code" / "generate.py",
    "cloudflare": ROOT / "CloudflareWorkersAI" / "PromptDiversityV2" / "code" / "generate.py",
    "gemini": ROOT / "Gemini" / "PromptDiversityV2" / "code" / "generate.py",
}
COUNT_COLUMNS = ("original", "nohide", "hide", "hidesmart", "otherLanguages")
COUNT_SOURCES = {
    "QWEN V2": (ROOT / "PromptDiversityV2" / "data",),
    "Gemini V2": (ROOT / "Gemini" / "PromptDiversityV2" / "data",
                  ROOT / "Gemini" / "PromptDiversityV2" / "languageEvaluationData"),
    "Groq": (ROOT / "Groq" / "PromptDiversityV2" / "data",
             ROOT / "Groq" / "PromptDiversityV2" / "languageEvaluationData"),
    "Cloudflare": (ROOT / "CloudflareWorkersAI" / "PromptDiversityV2" / "data",
                    ROOT / "CloudflareWorkersAI" / "PromptDiversityV2" / "languageEvaluationData"),
}


def print_data_counts():
    """Count accepted source records, excluding derived splits and combined exports."""
    counts = {}
    for provider, roots in COUNT_SOURCES.items():
        row = dict.fromkeys(COUNT_COLUMNS, 0)
        for root in roots:
            for path in sorted(root.rglob("tweets.jsonl")):
                with path.open(encoding="utf-8") as stream:
                    for line_number, line in enumerate(stream, 1):
                        if not line.strip():
                            continue
                        try:
                            tweet = json.loads(line)
                        except json.JSONDecodeError as exc:
                            raise RuntimeError(f"Invalid saved tweet at {path}:{line_number}") from exc
                        language = tweet.get("prompt_language")
                        if language in ("Spanish", "Ukrainian", "Chinese"):
                            row["otherLanguages"] += 1
                        elif language in ("English", "Russian"):
                            condition = tweet.get("class", tweet.get("four_class_label"))
                            column = str(condition).lower()
                            if column not in row or column == "otherLanguages":
                                raise RuntimeError(f"Unknown class at {path}:{line_number}: {condition}")
                            row[column] += 1
                        else:
                            raise RuntimeError(f"Unknown prompt language at {path}:{line_number}: {language}")
        counts[provider] = row
    widths = {column: max(len(column), *(len(f"{row[column]:,}") for row in counts.values()))
              for column in COUNT_COLUMNS}
    name_width = max(len("Generator"), *(len(name) for name in counts))
    print("\nCurrent saved tweets:", flush=True)
    print(f"{'Generator':<{name_width}}  " + "  ".join(f"{column:>{widths[column]}}" for column in COUNT_COLUMNS), flush=True)
    for provider, row in counts.items():
        print(f"{provider:<{name_width}}  " + "  ".join(f"{row[column]:>{widths[column]},}" for column in COUNT_COLUMNS), flush=True)


def stage_complete(name, script, stage):
    root = script.parents[1]
    if stage == "languages":
        return (root / "languageEvaluationData" / "splits" / "test.jsonl").is_file()
    filename = "all.jsonl" if name == "groq" else "test.jsonl"
    return (root / "data" / "splits" / filename).is_file()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--providers", default="groq,cloudflare,gemini",
                        help="Comma-separated provider order")
    parser.add_argument("--check", action="store_true",
                        help="Validate workbook selections and local keys; send no API requests")
    parser.add_argument("--counts-only", action="store_true",
                        help="Print current saved tweet counts without generating or requiring API keys")
    args = parser.parse_args(argv)
    if args.counts_only:
        print_data_counts()
        return 0
    names = [name.strip().lower() for name in args.providers.split(",")]
    if not names or len(names) != len(set(names)) or any(name not in GENERATORS for name in names):
        parser.error("--providers must list each of groq, cloudflare, gemini at most once")
    if key_store.key_file() is None:
        parser.error("Put provider keys in Tool - English/keys.txt")
    outcomes = {}
    for name in names:
        if not key_store.read_key(name):
            print(f"{name}: key missing from {key_store.key_file()}", flush=True)
            outcomes[name] = {"languages": "missing key", "base": "not run"}
            continue
        script = GENERATORS[name]
        outcomes[name] = {}
        provider_quota_exhausted = False
        for stage in ("languages", "base"):
            if not args.check:
                if stage_complete(name, script, stage):
                    outcomes[name][stage] = "complete"
                    continue
                if provider_quota_exhausted:
                    outcomes[name][stage] = "waiting after provider quota response"
                    continue
            command = [sys.executable, "-X", "utf8", str(script),
                       "validate" if args.check else "generate"]
            if stage == "languages":
                command.append("--language-eval")
            if not args.check:
                command.append("--no-daily-cap")
            if name == "gemini" and not args.check:
                command.append("--free-tier-confirmed")
            print(f"\n{name} {stage}: {'validating' if args.check else 'generating'}", flush=True)
            result = subprocess.run(command, check=False)
            outcomes[name][stage] = {0: "validated" if args.check else "complete",
                                     2: "provider rate limit or quota reached"}.get(
                result.returncode, f"error (exit {result.returncode})")
            if not args.check and result.returncode == 2:
                provider_quota_exhausted = True
            print(f"{name} {stage}: {outcomes[name][stage]}", flush=True)
        if not args.check and outcomes[name].get("languages") == outcomes[name].get("base") == "complete":
            sys.path.insert(0, str(ROOT / "PromptDiversityV2" / "generationCode"))
            import run as qwen_v2
            import instructions
            try:
                combined = language_evaluation.combine(script.parents[1], qwen_v2,
                                                       instructions, groq=name == "groq")
                if combined:
                    print(f"{name}: saved all_4300.jsonl", flush=True)
            except (RuntimeError, OSError, ValueError) as exc:
                outcomes[name]["combine"] = f"error ({exc})"
    print("\nDaily summary:", flush=True)
    for name, stages in outcomes.items():
        print(f"  {name}: " + ", ".join(f"{stage}={result}" for stage, result in stages.items()), flush=True)
    print_data_counts()
    return int(any(result.startswith("error") or result == "missing key"
                   for stages in outcomes.values() for result in stages.values()))


if __name__ == "__main__":
    sys.exit(main())
