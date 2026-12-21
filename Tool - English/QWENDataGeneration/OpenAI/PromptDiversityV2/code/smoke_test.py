"""Offline tests. No live OpenAI requests are made."""
import importlib.util
import json
import threading
import uuid
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

MODULE = Path(__file__).with_name("generate.py")
spec = importlib.util.spec_from_file_location("openai_v2_generation", MODULE)
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)


@pytest.fixture(scope="module")
def prepared():
    workbook = gen.bank.load_bank(42)
    class_data = gen.qwen_v2.load_instructions()
    assignments = gen.assignments_for(workbook, 42)
    manifest = gen.manifest_for(workbook, class_data, assignments, 42)
    hashes = {entry["assignment_id"]: entry["prompt_sha256"] for entry in manifest["assignments"]}
    for row in assignments:
        row["template"] = workbook["templates"][row["prompt_id"]]
        row["prompt"] = gen.qwen_v2.prompt_for(row, row["template"], class_data, 1)
        row["prompt_sha256"] = hashes[row["assignment_id"]]
    return assignments, manifest


def response(model, value, serial):
    from openai.types.chat import ChatCompletion
    return ChatCompletion.model_validate({
        "id": f"mock-{serial}", "object": "chat.completion", "created": 1, "model": model,
        "choices": [{"index": 0, "finish_reason": "stop", "logprobs": None,
                     "message": {"role": "assistant", "content": json.dumps({"tweets": [value]})}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 25, "total_tokens": 125}})


class FakeClient:
    def __init__(self, values):
        self.values = iter(values)
        self.calls = []
        self.mutex = threading.Lock()
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        with self.mutex:
            self.calls.append(kwargs)
            value = next(self.values)
            if isinstance(value, Exception):
                raise value
            return response(kwargs["model"], value, uuid.uuid4().hex)


def test_selection_balance_and_prompts(prepared):
    assignments, manifest = prepared
    assert len(assignments) == 1000
    assert Counter(row["condition"] for row in assignments) == {cls: 250 for cls in gen.CLASSES}
    assert all(26 <= int(row["task_family_id"].split("-")[1]) <= 50 for row in assignments)
    assert all(row["prompt_language"] == ("English" if row["condition"] == "Original" else "Russian") for row in assignments)
    assert gen.assignments_for(gen.bank.load_bank(42), 42)[0]["assignment_id"] == assignments[0]["assignment_id"]
    assert all(gen.sha(row["prompt"]) == entry["prompt_sha256"] for row, entry in zip(assignments, manifest["assignments"]))
    assert len({entry["assignment_id"] for entry in manifest["assignments"]}) == 1000


def test_plan_isolation_and_incompatibility(tmp_path, monkeypatch, prepared):
    _, manifest = prepared
    monkeypatch.setattr(gen, "DATA", tmp_path)
    plans = [gen.ensure_plan(model, manifest)[1] for model in gen.MODELS]
    assert len({plan["manifest_sha256"] for plan in plans}) == 1
    assert len({plan["model"] for plan in plans}) == 4
    changed = dict(manifest, seed=99)
    with pytest.raises(RuntimeError, match="manifest differs"):
        gen.ensure_plan(gen.MODELS[0], changed)


def test_response_and_duplicate_rejection():
    model = gen.MODELS[0]
    good = "The library has a new reading room, and I plan to visit this weekend."
    assert gen.parse_response(response(model, good, 1)) == good
    with pytest.raises(ValueError):
        gen.parse_response(response(model, good, 1).model_copy(update={"choices": []}))
    near = gen.instructions.qwen.NearIndex()
    near.add({"text": good, "split": "test"})
    assert gen.quality_reason(good, {gen.instructions.qwen.normalized(good)}, near, set(), gen.instructions.qwen.NearIndex()) == "duplicate"
    assert gen.quality_reason("short", set(), gen.instructions.qwen.NearIndex(), set(), gen.instructions.qwen.NearIndex()) == "invalid_english_length_or_format"
    assert gen.cost(gen.MODELS[2], 1_000_000, 0, 1_000_000) == .50


def test_interrupted_resume_and_mocked_errors(tmp_path, monkeypatch, prepared):
    from openai import APIStatusError
    import httpx

    assignments, manifest = prepared
    monkeypatch.setattr(gen, "DATA", tmp_path)
    monkeypatch.setattr(gen, "finalize_model", lambda *args: None)
    model = gen.MODELS[0]
    text1 = "The farmers market opens early on Saturday, so I am taking my neighbors."
    text2 = "Our neighborhood park looks wonderful after the spring rain today."
    args = SimpleNamespace(concurrency=1, max_api_retries=0, max_attempts_per_assignment=3,
                           max_usd=None, request_reserve_usd=.02)
    first = FakeClient([text1])
    gen.generate_model(first, model, assignments[:1], manifest, args, (set(), gen.instructions.qwen.NearIndex(), []))
    assert len(first.calls) == 1
    second = FakeClient([text1, text2])
    gen.generate_model(second, model, assignments[:2], manifest, args, (set(), gen.instructions.qwen.NearIndex(), []))
    rows = gen.read_rows(tmp_path / model / "accepted.jsonl")
    assert len(rows) == 2 and len(second.calls) == 2
    state = gen.read_json(tmp_path / model / "progress.json")
    assert state["rejection_reasons"]["duplicate"] == 1
    assert state["accepted_tweets"] == 2
    assert all(call["messages"] == [{"role": "user", "content": assignments[i]["prompt"]}]
               for i, call in ((1, second.calls[0]), (1, second.calls[1])))
    assert not list((tmp_path / model / "pending").glob("*.json"))

    error = APIStatusError("secret-credential-string", response=httpx.Response(404, request=httpx.Request("POST", "https://example.test")), body=None)
    broken = FakeClient([error])
    result = gen.request_one(broken, model, assignments[2], tmp_path / model, 0)
    assert result == {"error": "api_status_404", "retry": 0, "failed_attempts": 1, "fatal": True}
    assert "secret-credential-string" not in json.dumps(result)


def test_unavailable_model_and_final_validation(tmp_path, monkeypatch, prepared):
    assignments, manifest = prepared
    monkeypatch.setattr(gen, "DATA", tmp_path)
    model = gen.MODELS[0]
    gen.ensure_plan(model, manifest)
    wrong = FakeClient(["A long enough English tweet about the local community garden today."])
    original = wrong.create
    wrong.chat.completions.create = lambda **kwargs: response(gen.MODELS[1], "A long enough English tweet about the local community garden today.", 1)
    assert gen.request_one(wrong, model, assignments[0], tmp_path / model, 0)["error"] == "model_mismatch"
    with pytest.raises(RuntimeError, match="incomplete"):
        gen.finalize_model(model, assignments, manifest, (set(), gen.instructions.qwen.NearIndex(), []))


def test_final_dataset_output_and_balance(tmp_path, monkeypatch, prepared):
    assignments, manifest = prepared
    monkeypatch.setattr(gen, "DATA", tmp_path)
    model = gen.MODELS[0]
    rows = [{"assignment_id": row["assignment_id"], "class": row["condition"],
             "text": f"The local reading club meets today, reference {i}.",
             "generation_parameters": gen.request_parameters(model)}
            for i, row in enumerate(assignments)]
    monkeypatch.setattr(gen, "load_model_rows", lambda *args: (rows, set(), gen.instructions.qwen.NearIndex()))
    gen.finalize_model(model, assignments, manifest, (set(), gen.instructions.qwen.NearIndex(), []))
    assert len(gen.read_rows(tmp_path / model / "splits" / "test.jsonl")) == 1000
    assert (tmp_path / model / "splits" / "test.csv").exists()
    assert gen.read_json(tmp_path / model / "quality_report.json")["classes"] == {cls: 250 for cls in gen.CLASSES}
    rows[0]["class"] = "Original" if rows[0]["class"] != "Original" else "NoHide"
    with pytest.raises(RuntimeError, match="class imbalance"):
        gen.finalize_model(model, assignments, manifest, (set(), gen.instructions.qwen.NearIndex(), []))


def test_windows_replace_retry_and_pending_replay(tmp_path, monkeypatch, prepared):
    assignments, manifest = prepared
    target = tmp_path / "progress.json"
    actual_replace = gen.os.replace
    calls = []

    def briefly_locked(src, dst):
        calls.append((src, dst))
        if len(calls) == 1:
            raise PermissionError(5, "Access is denied")
        return actual_replace(src, dst)

    monkeypatch.setattr(gen.os, "replace", briefly_locked)
    gen.atomic_json(target, {"saved": True})
    assert gen.read_json(target) == {"saved": True} and len(calls) == 2
    assert not list(tmp_path.glob(".progress.json.*.tmp"))
    monkeypatch.setattr(gen.os, "replace", actual_replace)

    monkeypatch.setattr(gen, "DATA", tmp_path / "data")
    monkeypatch.setattr(gen, "finalize_model", lambda *args: None)
    model = gen.MODELS[0]
    root, _ = gen.ensure_plan(model, manifest)
    pending = root / "pending" / f"{assignments[0]['assignment_id']}.json"
    gen.atomic_json(pending, {"assignment_id": assignments[0]["assignment_id"],
                              "response": response(model, "The community garden opened this morning, and everyone brought seeds.", "pending").model_dump(mode="json")})
    fake = FakeClient([])
    args = SimpleNamespace(concurrency=1, max_api_retries=0, max_attempts_per_assignment=3,
                           max_usd=None, request_reserve_usd=.02)
    gen.generate_model(fake, model, assignments[:1], manifest, args,
                       (set(), gen.instructions.qwen.NearIndex(), []))
    assert len(fake.calls) == 0
    assert len(gen.read_rows(root / "accepted.jsonl")) == 1
    assert not pending.exists()


def test_raised_retry_budget_resumes_same_assignment(tmp_path, monkeypatch, prepared):
    assignments, manifest = prepared
    monkeypatch.setattr(gen, "DATA", tmp_path)
    monkeypatch.setattr(gen, "finalize_model", lambda *args: None)
    model = gen.MODELS[0]
    assignment = assignments[0]
    root, plan = gen.ensure_plan(model, manifest)
    state = gen.progress_default()
    state["attempts_by_assignment"] = {assignment["assignment_id"]: 12}
    gen.atomic_json(root / "progress.json", state)
    fake = FakeClient(["The community center hosts a book exchange every Sunday afternoon."])
    args = SimpleNamespace(concurrency=1, max_api_retries=0, max_attempts_per_assignment=48,
                           max_usd=None, request_reserve_usd=.02)
    gen.generate_model(fake, model, assignments[:1], manifest, args,
                       (set(), gen.instructions.qwen.NearIndex(), []))
    assert len(fake.calls) == 1
    assert fake.calls[0]["messages"] == [{"role": "user", "content": assignment["prompt"]}]
    assert gen.read_rows(root / "accepted.jsonl")[0]["assignment_id"] == assignment["assignment_id"]
    assert gen.read_json(root / "generation_plan.json") == plan


def test_credential_required_without_api_call(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(gen.key_store, "read_key", lambda provider: None)
    with pytest.raises(RuntimeError, match="credential missing"):
        gen.main(["generate", "--seed", "42"])
