"""Time two local ten-tweet Qwen requests without saving generated data."""
from __future__ import annotations

import time

import bank
import instructions
import run


def main():
    instructions.qwen.verify_model()
    workbook = bank.load_bank(42)
    class_data = run.load_instructions()
    for cls in ("Original", "HideSmart"):
        assignment = next(row for row in workbook["assignments"]
                          if row["dataset_role"] == bank.PRIMARY and row["condition"] == cls)
        template = workbook["templates"][assignment["prompt_id"]]
        started = time.monotonic()
        content = run.model_request(run.prompt_for(assignment, template, class_data, 10),
                                    10, 42, .8, 600)
        seconds = time.monotonic() - started
        tweets = run.parse_response(content, 10)
        valid = sum(run.english_tweet(tweet) for tweet in tweets)
        print(f"{cls}: {seconds:.1f}s / 10 tweets; {valid}/10 valid English outputs", flush=True)


if __name__ == "__main__":
    main()
