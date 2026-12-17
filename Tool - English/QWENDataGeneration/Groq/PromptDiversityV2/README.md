# Groq PromptDiversityV2 generation

This generator uses the authoritative `QWENDataGeneration/PromptDiversityV2/QWEN_Prompt_Diversity_Master_Bank.xlsx` and the same Qwen V2 prompt builder and class instructions. It selects **TF-001 through TF-025**, while the Gemini V2 generator uses TF-026 through TF-050. It selects 250 assignments for each of Original, NoHide, Hide, and HideSmart, then generates four distinct English tweets per assignment for **4,000 base tweets**. A separate `--language-eval` stage generates 300 more tweets: 100 each from Spanish, Ukrainian, and Chinese prompt assignments. It records generator, model, prompt, topic, batch, and seed metadata.

The default Groq-hosted model is `openai/gpt-oss-20b`. It is configurable with `--model`. The key is read from `GROQ_API_KEY` or `Tool - English/keys.txt`; it is never written to a dataset or configuration file. The request uses strict JSON schema because JSON object mode returned `json_validate_failed` for the workbook prompt. Rate limits and quotas vary by account. The script stops on repeated rate limits or its configured daily cap, then resumes from saved JSONL records and a pending-response journal. The default cap is 900 requests per UTC day.

From `GS Official` in PowerShell:

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r 'Tool - English\QWENDataGeneration\Groq\PromptDiversityV2\code\requirements.txt'
& $py -X utf8 'Tool - English\QWENDataGeneration\Groq\PromptDiversityV2\code\generate.py' validate
& $py -X utf8 'Tool - English\QWENDataGeneration\Groq\PromptDiversityV2\code\generate.py' generate --model openai/gpt-oss-20b --tweets-per-assignment 4 --seed 42
```

Repeat the `generate` command to resume. Use `status` to report saved counts. On completion the script creates `data/splits/all.jsonl`, `train.jsonl`, `validation.jsonl`, `test.jsonl`, and `data/quality_report.json`. Groq uses Qwen V2's exact family split for TF-001 through TF-025, so matching prompt families have the same split in both datasets. The Groq and Qwen primary datasets share these prompts and topics; treat them as related when designing train/test comparisons.
