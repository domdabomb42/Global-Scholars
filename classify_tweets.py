"""Resumable tweet-level mBERT and Bifrost inference. No model training."""
import argparse
import hashlib
import importlib.metadata
import json
import sqlite3
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

MODELS = {
    "mbert": "trokhymovych/mbert-ai-bot-detector",
    "bifrost": "NbAiLab/bifrost-translation-source-classifier",
}
SCORE_FIELDS = {
    "mbert": ("human_probability", "ai_generated_probability"),
    "bifrost": ("russian_source_probability", "ukrainian_source_probability", "english_source_probability",
                "non_english_source_probability", "most_likely_source", "top_five_sources_json"),
}


def database(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("CREATE TABLE IF NOT EXISTS predictions(model TEXT, row_id INTEGER, result TEXT, error TEXT, PRIMARY KEY(model,row_id))")
    con.execute("CREATE TABLE IF NOT EXISTS text_cache(model TEXT, text_hash TEXT, result TEXT, error TEXT, PRIMARY KEY(model,text_hash))")
    con.execute("CREATE TABLE IF NOT EXISTS run_meta(model TEXT PRIMARY KEY, detail TEXT)")
    return con


def model_bundle(which, revision, device):
    import torch
    from huggingface_hub import model_info
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    repo = MODELS[which]
    resolved = model_info(repo, revision=revision).sha
    tokenizer = AutoTokenizer.from_pretrained(repo, revision=resolved)
    model = AutoModelForSequenceClassification.from_pretrained(repo, revision=resolved).to(device).eval()
    labels = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
    if which == "mbert":
        if labels != {0: "label_0", 1: "label_1"}:
            raise RuntimeError(f"Unexpected mBERT label mapping: {labels}")
    else:
        if not {"rus", "ukr", "eng"}.issubset(set(labels.values())):
            raise RuntimeError(f"Bifrost source labels missing: {labels}")
    max_length = min(512, tokenizer.model_max_length if tokenizer.model_max_length < 100000 else 512)
    return tokenizer, model, labels, resolved, max_length


def format_result(which, probabilities, labels):
    if which == "mbert":
        return {"human_probability": float(probabilities[0]), "ai_generated_probability": float(probabilities[1])}
    by_label = {labels[i]: float(probabilities[i]) for i in range(len(probabilities))}
    top = sorted(by_label.items(), key=lambda x: x[1], reverse=True)[:5]
    return {"russian_source_probability": by_label["rus"],
            "ukrainian_source_probability": by_label["ukr"],
            "english_source_probability": by_label["eng"],
            "non_english_source_probability": 1.0 - by_label["eng"],
            "most_likely_source": top[0][0],
            "top_five_sources_json": json.dumps([{"language": x, "probability": y} for x, y in top])}


def predict_adaptive(texts, tokenizer, model, labels, which, device, batch_size, max_length):
    import torch
    output = []
    pos = 0
    current = batch_size
    while pos < len(texts):
        portion = texts[pos:pos + current]
        try:
            encoded = tokenizer(portion, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
            encoded = {k: v.to(device) for k, v in encoded.items()}
            with torch.inference_mode(), torch.autocast(device_type="cuda", enabled=device == "cuda"):
                logits = model(**encoded).logits
                scores = torch.softmax(logits.float(), dim=-1).cpu().tolist()
            output += [(format_result(which, p, labels), None) for p in scores]
            pos += len(portion)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if current > 1:
                current = max(1, current // 2)
                print(f"CUDA OOM; reducing batch size to {current}", flush=True)
            else:
                output.append((None, "CUDA OOM at batch size 1"))
                pos += 1
        except Exception as exc:
            if current > 1:
                current = max(1, current // 2)
            else:
                output.append((None, f"{type(exc).__name__}: {exc}"))
                pos += 1
    return output


def input_batches(path, limit, rows_per_chunk):
    parquet = pq.ParquetFile(path)
    seen = 0
    for batch in parquet.iter_batches(batch_size=rows_per_chunk, columns=["text"]):
        texts = batch.column(0).to_pylist()
        if limit is not None:
            texts = texts[:max(0, limit - seen)]
        if not texts:
            break
        yield seen, texts
        seen += len(texts)


def run_model(which, input_path, state_path, limit, batch_size, rows_per_chunk, revision):
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    con = database(state_path)
    previous = con.execute("SELECT detail FROM run_meta WHERE model=?", (which,)).fetchone()
    tokenizer, model, labels, resolved, max_length = model_bundle(which, revision, device)
    meta = {"repo": MODELS[which], "revision": resolved, "labels": labels, "max_length": max_length,
            "device": device, "fp16_autocast": device == "cuda", "input": str(input_path.resolve()),
            "input_bytes": input_path.stat().st_size, "limit": limit,
            "torch": torch.__version__, "transformers": importlib.metadata.version("transformers"),
            "tokenizer": tokenizer.__class__.__name__, "preprocessing": "Original text; tokenizer truncation and dynamic padding"}
    if previous and any(json.loads(previous[0]).get(k) != meta[k] for k in ("revision", "input", "input_bytes", "limit")):
        raise RuntimeError(f"Existing {which} checkpoint is for a different model or input; choose another --state")
    con.execute("INSERT OR REPLACE INTO run_meta VALUES (?,?)", (which, json.dumps(meta)))
    con.commit()
    started = time.monotonic()
    total = min(limit, pq.ParquetFile(input_path).metadata.num_rows) if limit else pq.ParquetFile(input_path).metadata.num_rows
    completed = 0
    for first, texts in input_batches(input_path, limit, rows_per_chunk):
        ids = list(range(first, first + len(texts)))
        done = {x[0] for x in con.execute("SELECT row_id FROM predictions WHERE model=? AND row_id BETWEEN ? AND ?",
                                          (which, ids[0], ids[-1]))}
        pending = [(i, text) for i, text in zip(ids, texts) if i not in done]
        if pending:
            unique = {}
            for _, text in pending:
                if isinstance(text, str) and text:
                    unique.setdefault(hashlib.sha256(text.encode("utf-8")).hexdigest(), text)
            cached = {}
            for key in unique:
                row = con.execute("SELECT result,error FROM text_cache WHERE model=? AND text_hash=?", (which, key)).fetchone()
                if row:
                    cached[key] = (json.loads(row[0]) if row[0] else None, row[1])
            missing = [(key, text) for key, text in unique.items() if key not in cached]
            if missing:
                results = predict_adaptive([text for _, text in missing], tokenizer, model, labels, which,
                                           device, batch_size, max_length)
                for (key, _), (result, error) in zip(missing, results):
                    cached[key] = (result, error)
                    con.execute("INSERT OR REPLACE INTO text_cache VALUES (?,?,?,?)",
                                (which, key, json.dumps(result) if result else None, error))
            for i, text in pending:
                result, error = cached[hashlib.sha256(text.encode("utf-8")).hexdigest()] if isinstance(text, str) and text else (None, "missing text")
                con.execute("INSERT INTO predictions VALUES (?,?,?,?)",
                            (which, i, json.dumps(result) if result else None, error))
            con.commit()
        completed += len(texts)
        elapsed = time.monotonic() - started
        speed = completed / elapsed if elapsed else 0
        memory = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0
        print(f"{which}: {completed:,}/{total:,}; {speed:.1f} tweets/s; elapsed {elapsed:.0f}s; "
              f"ETA {(total-completed)/speed/60:.1f} min; peak GPU {memory:.2f} GiB", flush=True)
    duration = time.monotonic() - started
    meta.update(runtime_seconds=duration, throughput_tweets_per_second=total / duration if duration else None)
    con.execute("INSERT OR REPLACE INTO run_meta VALUES (?,?)", (which, json.dumps(meta)))
    con.commit(); con.close()
    del model
    if device == "cuda":
        torch.cuda.empty_cache()


def combine(input_path, state_path, output_path, limit=None):
    con = database(state_path)
    parquet = pq.ParquetFile(input_path)
    expected = min(limit, parquet.metadata.num_rows) if limit else parquet.metadata.num_rows
    for which in MODELS:
        count = con.execute("SELECT COUNT(*) FROM predictions WHERE model=? AND row_id<?", (which, expected)).fetchone()[0]
        if count not in (0, expected):
            raise RuntimeError(f"{which} has {count}/{expected} predictions; finish or resume before combining")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp = output_path.with_suffix(".parquet.tmp")
    writer = None
    start = 0
    try:
        for batch in parquet.iter_batches(batch_size=10000):
            if start >= expected:
                break
            table = pa.Table.from_batches([batch]).slice(0, expected - start)
            n = table.num_rows
            for which, fields in SCORE_FIELDS.items():
                records = {i: (json.loads(value) if value else {}, error) for i, value, error in
                           con.execute("SELECT row_id,result,error FROM predictions WHERE model=? AND row_id>=? AND row_id<?",
                                       (which, start, start+n))}
                for field in fields:
                    values = [records.get(i, ({}, None))[0].get(field) for i in range(start, start+n)]
                    kind = pa.string() if field in ("most_likely_source", "top_five_sources_json") else pa.float64()
                    table = table.append_column(field, pa.array(values, type=kind))
                table = table.append_column(f"{which}_error", pa.array([records.get(i, ({}, None))[1] for i in range(start, start+n)]))
            if writer is None:
                writer = pq.ParquetWriter(temp, table.schema, compression="zstd")
            writer.write_table(table)
            start += n
    finally:
        if writer:
            writer.close()
        con.close()
    if writer is None:
        raise RuntimeError("Empty input")
    temp.replace(output_path)
    print(f"Saved {start:,} rows to {output_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("download-models", "run", "combine", "verify"))
    p.add_argument("--model", choices=("mbert", "bifrost", "all"), default="all")
    p.add_argument("--input", type=Path, default=Path("data/tweets_sample.parquet"))
    p.add_argument("--output", type=Path, default=Path("results/tweets_sample_classified.parquet"))
    p.add_argument("--state", type=Path, default=Path("results/inference.sqlite"))
    p.add_argument("--limit", type=int)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--checkpoint-every", type=int, default=10000)
    p.add_argument("--revision-mbert", default="main")
    p.add_argument("--revision-bifrost", default="main")
    a = p.parse_args()
    if a.command == "verify":
        con = database(a.state)
        expected = min(a.limit, pq.ParquetFile(a.input).metadata.num_rows) if a.limit else pq.ParquetFile(a.input).metadata.num_rows
        for which in MODELS:
            count, low, high = con.execute("SELECT COUNT(*),MIN(row_id),MAX(row_id) FROM predictions WHERE model=? AND row_id<?",
                                            (which, expected)).fetchone()
            failures = con.execute("SELECT COUNT(*) FROM predictions WHERE model=? AND row_id<? AND error IS NOT NULL",
                                   (which, expected)).fetchone()[0]
            print(f"{which}: {count:,}/{expected:,} rows, {failures:,} failures, index range {low}..{high}")
        con.close()
        return
    if a.command == "combine":
        combine(a.input, a.state, a.output, a.limit)
        return
    selected = list(MODELS) if a.model == "all" else [a.model]
    if a.command == "download-models":
        from huggingface_hub import snapshot_download
        for which in selected:
            revision = a.revision_mbert if which == "mbert" else a.revision_bifrost
            print(which, snapshot_download(MODELS[which], revision=revision))
        return
    for which in selected:
        revision = a.revision_mbert if which == "mbert" else a.revision_bifrost
        run_model(which, a.input, a.state, a.limit, a.batch_size, a.checkpoint_every, revision)


if __name__ == "__main__":
    main()
