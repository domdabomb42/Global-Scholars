# Efficient Running: all English tweets with mBERT

This folder processes the complete paginated BwandoWando Kaggle file manifest. It downloads one source file to a temporary directory, streams its rows through the **existing** `classify_tweets.py` mBERT model/tokenizer/scoring functions, writes compressed Parquet shards, and deletes the temporary source file. It does not run Bifrost or ELECTRA. No tweet text is written to output shards or checkpoint tables.

## Setup (PowerShell, from the project root)

```powershell
.\.venv\Scripts\python.exe -m pip install pyarrow kaggle filelock matplotlib pandas duckdb transformers huggingface_hub safetensors
.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"
```

Install a CUDA PyTorch build first if the last command prints `False`. Kaggle authentication uses `%USERPROFILE%\.kaggle\kaggle.json`.

## Small test

```powershell
.\.venv\Scripts\python.exe 'Efficient Running\run_all_english.py' --source parquet --input data/tweets_sample.parquet --output-dir 'Efficient Running\test_output' --limit-english 100 --checkpoint-rows 40 --batch-size 32
```

The test already completed on CUDA: 100 English rows produced 100 rows in three Parquet shards, with no null scores or prediction failures. A second run left the count at 100.

The Kaggle path was also tested with a 25-English-tweet limit. It scanned 38 source rows, wrote 25 scored rows, recorded no failures, and removed its temporary source directory after completion.

## Full dataset

```powershell
.\.venv\Scripts\python.exe 'Efficient Running\run_all_english.py' --source kaggle --output-dir results\efficient_all_english --batch-size 0 --checkpoint-rows 10000
```

Repeat **the same command** to resume. Batch size `0` chooses an initial size from available VRAM; CUDA out-of-memory errors automatically reduce it. The model is resolved to a specific Hugging Face commit and checked against the revision in the checkpoint. The Kaggle file manifest and dependency/model settings are stored in `checkpoint.sqlite`.

## Random maximum of 50,000 tweets per day

Use `run_random_daily.py` for a uniform random sample of up to 50,000 unique English tweet IDs from **each available calendar day**. It scans all English rows for a day before scoring its selected tweets. Algorithm R reservoir sampling uses seed 42 combined with the ISO date. Candidate tweet text remains only in a bounded in-memory reservoir, then is discarded after mBERT inference; no text is written to Parquet or SQLite. A day that has fewer than 50,000 eligible unique tweets contributes all of them. Checkpoints are committed after each day. If interrupted mid-day, that day is rescanned with the same seed; completed days are skipped.

```powershell
.\.venv\Scripts\python.exe 'Efficient Running\run_random_daily.py' --source kaggle --tweets-per-day 50000 --seed 42 --batch-size 0 --output-dir results\efficient_random_50k
```

Repeat the command unchanged to resume. This is a **random sample**, whereas `run_all_english.py --max-tweets-per-day 50000` keeps the first tweets encountered. The random path may download a source file again when that file covers multiple dates. The current manifest maps 461 files to 473 available dates, so the output has at most 23.65 million tweets before cross-day duplicate-ID removal.

The random path passed a local 100-row test with a 10-tweet cap: its selected IDs matched an independent fixed-seed reservoir calculation, all scores were present, and a resume run left the output at 10 rows.

Each `part-*.parquet` contains exactly six columns: `tweet_id`, `user_id`, `timestamp`, `mbert_score` (float32, P(LABEL_1)), `hashtag_classification`, and `tweet_length` (Unicode characters). The checkpoint SQLite database stores tweet IDs to avoid duplicate output, file offsets, errors, and progress, without tweet text. Rows without tweet IDs remain in output and cannot be deduplicated across files.

The hashtag lists are the existing lists from `plot_opinion_graph.py`, matched without regard to case. To fit one output category, side-specific tags take precedence over neutral tags; tweets with both pro-Russian and pro-Ukrainian tags are classified as `neutral`. This differs from the earlier overlapping graph groups, where one tweet could appear in multiple lines.

## Analysis of text-free output

```powershell
.\.venv\Scripts\python.exe 'Efficient Running\analyze.py' opinion --input-dir results\efficient_all_english --frequency month --output results\efficient_opinion_monthly.png
.\.venv\Scripts\python.exe 'Efficient Running\analyze.py' opinion --input-dir results\efficient_all_english --frequency day --output results\efficient_opinion_daily.png
.\.venv\Scripts\python.exe 'Efficient Running\analyze.py' accounts --input-dir results\efficient_all_english --output results\efficient_account_month.csv
```

Analysis commands read only completed Parquet shards. Scores are uncertain tweet-level text signals, not verified account identities or affiliations.

## Recovery and storage

Output shards are written to temporary files and atomically renamed. The SQLite transaction then records completed source-row offsets and tweet IDs. On restart, orphan shards and stale temporary source directories are removed; committed shards are verified before processing resumes. A lock prevents two runs from writing to the same output directory.

The Kaggle manifest previously listed 461 files totaling approximately 47.5 GB. The pipeline downloads one file at a time, so it does not need that much free space at once, but the Parquet shards and tweet-ID checkpoint database will grow with the number of tweets. Progress ETA uses completed source-file bytes and becomes available after the first file.
