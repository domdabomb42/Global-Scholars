# OpenAI PromptDiversityV2 held-out generation

This pipeline uses the authoritative `PromptDiversityV2/QWEN_Prompt_Diversity_Master_Bank.xlsx`, the canonical class instruction JSON, and the existing Qwen V2 prompt builder. It selects the same 1,000 held-out assignments as Gemini V2: 250 each for Original, NoHide, Hide, and HideSmart, from TF-026 through TF-050. Original uses English prompts; the other classes use Russian prompts. Every request asks for one English tweet. No classifier predictions affect acceptance.

## Run from GS Official (PowerShell)

```powershell
.\.venv\Scripts\python.exe -m pip install -r "Tool - English\QWENDataGeneration\OpenAI\PromptDiversityV2\code\requirements.txt"
.\.venv\Scripts\python.exe -X utf8 "Tool - English\QWENDataGeneration\OpenAI\PromptDiversityV2\code\generate.py" validate
.\.venv\Scripts\python.exe -X utf8 "Tool - English\QWENDataGeneration\OpenAI\PromptDiversityV2\code\generate.py" generate --seed 42
.\.venv\Scripts\python.exe -X utf8 "Tool - English\QWENDataGeneration\OpenAI\PromptDiversityV2\code\generate.py" status
```

Set `OPENAI_API_KEY` in the environment or add an `OpenAI: ...` entry to `Tool - English/keys.txt`. The key is never copied into outputs. `generate` runs the GPT-4 snapshots before GPT-5.1, resumes incomplete assignments, validates each model, then finalizes combined `data/splits/test.jsonl` and `test.csv`. Repeating the same `generate --seed 42` command resumes. Use `--model SNAPSHOT` to run one model, repeating the flag if desired. `finalize` requires all four complete. `--concurrency` defaults to 4 (maximum 16); `--max-usd` sets an estimated spending cap. The default in-flight reserve is $0.02/request; `--request-reserve-usd` can raise it. Caps are estimates because API usage is only known after a response. `--max-api-retries` bounds API retries; `--max-attempts-per-assignment` defaults to 48 and bounds rejected generations per assignment across resumes. Increasing that limit preserves the same assignment and rendered prompt.

The shared `data/generation_manifest.json` fixes assignment order, workbook and instruction hashes, topic and framing metadata, and the SHA-256 of each fully rendered prompt. Each model has an isolated generation plan, progress, event log, accepted JSONL checkpoint, quality report, and JSONL/CSV test split. Pending API responses are durably saved before acceptance processing. Existing plans reject changed inputs or settings. Progress is printed after each response. Cross-model exact and near duplicates are reported but retained.

## API and pricing assumptions

All snapshots use the official Python SDK `chat.completions.create`, one user message, no tools or conversation history, strict JSON schema `{ "tweets": ["..."] }`, temperature 0.8, and `max_completion_tokens=256`. GPT-5.1 additionally sets `reasoning_effort="none"`; that parameter does not apply to GPT-4. The service may still reject a model inaccessible to the account; this stops the run without substitution. Responses with another model ID are rejected.

The cost tracker uses standard, uncached input/output/cached-input USD per million tokens: gpt-4o-mini $0.15/$0.60/$0.075; gpt-4o $2.50/$10/$1.25; gpt-4.1 $2/$8/$0.50; gpt-5.1 $1.25/$10/$0.125. These are estimates and exclude taxes and any service-tier differences. At an illustrative 300 input and 80 output tokens per accepted tweet, without retries or caching, 4,000 tweets cost about **$4.06**. Actual cost depends on prompt length, output length, rejected generations, and retries. See [OpenAI pricing](https://developers.openai.com/api/docs/pricing), [structured outputs](https://developers.openai.com/api/docs/guides/structured-outputs?api-mode=chat), [GPT-5.1 parameter compatibility](https://developers.openai.com/api/docs/guides/latest-model?model=gpt-5.2), and [deprecations](https://developers.openai.com/api/docs/deprecations). As listed on December 20, 2026, the three GPT-4 snapshots are scheduled to shut down January 14, 2027, and GPT-5.1 April 1, 2027.

## Quality and scope

The runner reuses the repository's English detector, normalization, and near-duplicate index. It checks length 20–280, one structured tweet, metadata, IDs, and within-model duplication. It scans existing QWENDataGeneration JSONL/CSV records marked `train` or `validation` for exact and near leakage; missing checks are called out in quality reports. It does not modify prior datasets or make any social media calls.

Run offline tests with:

```powershell
.\.venv\Scripts\python.exe -m pytest -q "Tool - English\QWENDataGeneration\OpenAI\PromptDiversityV2\code\smoke_test.py"
```
