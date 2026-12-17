"""Offline checks for Cloudflare workbook selection and finalization."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import types
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import generate as cloudflare_v2


def main():
    workbook = cloudflare_v2.bank.load_bank(42)
    class_data = cloudflare_v2.qwen_v2.load_instructions()
    assignments = cloudflare_v2.select_assignments(workbook, 42)
    assert len(assignments) == 1000
    assert Counter(row["condition"] for row in assignments) == {cls: 250 for cls in cloudflare_v2.CLASSES}
    assert {int(row["task_family_id"].split("-")[1]) for row in assignments} == set(range(26, 51))
    assert Counter((row["condition"], row["prompt_language"]) for row in assignments) == {
        ("Original", "English"): 250, ("NoHide", "Russian"): 250,
        ("Hide", "Russian"): 250, ("HideSmart", "Russian"): 250}
    for assignment in assignments:
        template = workbook["templates"][assignment["prompt_id"]]
        prompt = cloudflare_v2.qwen_v2.prompt_for(assignment, template, class_data, 4)
        assert template["prompt_template"] in prompt and "tweets" in prompt
    assert cloudflare_v2.parse_tweets('{"tweets":["first","second"]}', 2) == ["first", "second"]
    try:
        cloudflare_v2.parse_tweets('{"tweets":["first"]}', 2)
    except ValueError:
        pass
    else:
        raise AssertionError("Malformed response was accepted")
    smoke = cloudflare_v2.select_assignments(workbook, 42, smoke=True)
    args = SimpleNamespace(model=cloudflare_v2.DEFAULT_MODEL, seed=42, smoke=True, tweets_per_assignment=4)
    with tempfile.TemporaryDirectory(prefix="cloudflare-v2-test-") as folder:
        root = Path(folder)
        plan = cloudflare_v2.make_plan(args, workbook, smoke, root)
        assert cloudflare_v2.make_plan(args, workbook, smoke, root) == plan
        for index, assignment in enumerate(smoke):
            template = workbook["templates"][assignment["prompt_id"]]
            row = {"tweet_id": f"SMOKE-{index}",
                   "text": f"A distinct English tweet about the neighborhood meeting today, number {index}.",
                   "assignment_id": assignment["assignment_id"],
                   "prompt_id": assignment["prompt_id"],
                   "task_family_id": assignment["task_family_id"],
                   "class": assignment["condition"],
                   "prompt_language": assignment["prompt_language"],
                   "output_language": "English", "split": "test",
                   "model": args.model, "generator": "CloudflareWorkersAI"}
            cloudflare_v2.instructions.qwen.append_rows(root / assignment["condition"] / "tweets.jsonl", [row])
        cloudflare_v2.finish(root, workbook, plan)
        messages = [
            "My favorite part of the museum visit was the quiet gallery where the old maps were displayed.",
            "The bus was late again this morning, so I listened to a podcast while I waited downtown.",
            "I tried a spicy lentil soup for dinner and saved the leftovers for tomorrow's lunch.",
            "A thunderstorm rolled through the neighborhood overnight and left the sidewalks covered in leaves.",
        ]
        calls = []

        class FakeResponse:
            status_code = 200
            ok = True

            def __init__(self, text):
                self.text = text

            def json(self):
                return {"model": args.model, "choices": [{"message": {
                    "content": json.dumps({"tweets": [self.text]})}}]}

        class FakeSession:
            def __init__(self):
                self.headers = {}

            def post(self, url, json, timeout):
                assert url.endswith("/ai/v1/chat/completions")
                assert json["model"] == args.model
                calls.append(json)
                return FakeResponse(messages[len(calls) - 1])

            def close(self):
                pass

        fake_requests = types.ModuleType("requests")
        fake_requests.Session = FakeSession
        fake_requests.RequestException = Exception
        prior = sys.modules.get("requests")
        prior_key = os.environ.get("CLOUDFLARE_API_TOKEN")
        sys.modules["requests"] = fake_requests
        os.environ["CLOUDFLARE_API_TOKEN"] = "offline-smoke-placeholder"
        args.account_id = "a" * 32
        args.max_attempts_per_assignment = 3
        args.max_rate_retries = 3
        args.max_requests_per_day = 10
        args.requests_per_minute = 1e9
        try:
            api_root = root / "mock_api"
            api_root.mkdir()
            api_plan = cloudflare_v2.make_plan(args, workbook, smoke, api_root)
            assert cloudflare_v2.generate(args, api_root, workbook, smoke, class_data, api_plan) == 0
            assert len(calls) == 4
            assert cloudflare_v2.generate(args, api_root, workbook, smoke, class_data, api_plan) == 0
            assert len(calls) == 4
        finally:
            if prior is None:
                del sys.modules["requests"]
            else:
                sys.modules["requests"] = prior
            if prior_key is None:
                del os.environ["CLOUDFLARE_API_TOKEN"]
            else:
                os.environ["CLOUDFLARE_API_TOKEN"] = prior_key
    print("PASS: 1,000 Russian-section assignments, finalization, mocked API calls, and resume")


if __name__ == "__main__":
    main()
