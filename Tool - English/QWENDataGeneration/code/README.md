# Qwen-to-BERTweet experiment

Run commands from `GS Official` using the root `.venv`. The locally installed Ollama model is **`qwen3.5:4b`**, verified with `ollama list` and the local API. No other Qwen model is downloaded. The original BERTweet-base checkpoint is already in the local Hugging Face cache; fresh training starts from that base, never from an existing fine-tuned classifier.

## Full run

1. Generate 1,000 tweets in each of Original, NoHide, Hide, and HideSmart, then split:

   ```powershell
   .\.venv\Scripts\python.exe 'Tool - English\QWENDataGeneration\code\run.py' generate-and-split
   ```

2. Train the new binary model and compare it with the existing binary BERTweet on the same untouched test split:

   ```powershell
   .\.venv\Scripts\python.exe 'Tool - English\ModelCode\BERTweetBinaryQWEN\code\train_evaluate.py'
   ```

3. Run both stages sequentially (also resumes completed generation batches and reuses an existing new checkpoint):

   ```powershell
   .\.venv\Scripts\python.exe 'Tool - English\QWENDataGeneration\code\run.py' all
   ```

The generator's `--tweets-per-class` default is 1,000. It accepts multiples of ten from 30 to 4,400. Each selected topic contributes one independent request of ten tweets per class. For the default, 100 matched topics are assigned 70 train / 15 validation / 15 test before generation, yielding **700/150/150 tweets per class**. Topic groups and generation batches stay intact. Source prompt variant slots 42–49 are reserved for test; 0–34 train, 35–41 validation. The four prompts for a topic are taken from matching sample IDs in the existing source datasets. The original class instructions are retained; only tweet count and JSON response format are adapted. No tweet text is assembled from templates.

The local `/api/chat` request contains one user message, `think: false`, `stream: false`, and JSON output format. Responses must contain exactly ten strings; tweets over 280 characters, tweets detected as non-English, exact duplicates, and near duplicates that would cross splits are rejected. Each accepted batch is appended and flushed to disk. Repeating the command resumes missing batches. The split audit records class balance, topic/template isolation, and measured near-duplicate rates. Near-duplicate detection uses shared token trigrams followed by text similarity at 0.88; it is an approximation and may miss paraphrases.

Training uses class weights computed from the new training split, dynamic padding, mixed precision on supported CUDA GPUs, three epochs at 2e-5, validation-based early stopping, and one retained best model checkpoint. Ollama is asked to unload Qwen before training. Model comparison uses threshold 0.5 for both models, with no test-set threshold selection. Predictions, metrics, ROC/PR plots, group-aware bootstrap intervals, and baselines are written under `ModelCode/BERTweetBinaryQWEN/evaluation`.

## Smoke run

The isolated smoke command is:

```powershell
.\.venv\Scripts\python.exe 'Tool - English\QWENDataGeneration\code\run.py' all --smoke --tweets-per-class 30
```

It writes only to `QWENDataGeneration/smokeTests` and `ModelCode/BERTweetBinaryQWEN/smokeTests`. The smoke trainer performs two optimizer steps, then compares both models on the tiny held-out set. No smoke checkpoint or data path is read by full commands.

Observed smoke run: 120 tweets, 30 per class, and 40 per split (one matched topic per split). It used 12 successful ten-tweet responses and recorded 10 failed or malformed response attempts during development. Qwen sometimes returned the JSON key `twits`; the parser now accepts a single unambiguous list field. The resumed post-fix segment generated 50 tweets in 43.75 seconds, about **1.14 accepted tweets/second**. The two-step smoke training took 8.1 seconds and peaked at 2.53 GiB GPU memory. End-to-end smoke rerun passed using saved data and checkpoint. These are functional checks, not meaningful classifier performance estimates: there is only one topic in each smoke split.

At the observed post-fix speed, 4,000 tweets would take roughly **one hour** of generation, with variation from retries and prompt length. Full BERTweet training is expected to take **roughly 5–20 minutes** on the RTX 3060; the two-step smoke is too short for a precise estimate. No full generation or training was run during implementation.
