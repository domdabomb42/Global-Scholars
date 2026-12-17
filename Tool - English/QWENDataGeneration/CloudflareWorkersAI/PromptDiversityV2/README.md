# Cloudflare Workers AI PromptDiversityV2

This isolated generator uses the authoritative Qwen Prompt Diversity V2 master workbook, prompt builder, and class instructions. It selects TF-026 through TF-050 from the **Russian prompt-language evaluation section**: 250 assignments each for NoHide, Hide, and HideSmart, plus 250 English Original controls. Four English tweets per assignment produce 1,000 per class and 4,000 base tweets. A separate `--language-eval` stage generates 300 more tweets: 100 each from Spanish, Ukrainian, and Chinese prompt assignments.

Gemini uses the same Russian and Original workbook assignments from TF-026 through TF-050. Groq uses the primary Russian and Original assignments from TF-001 through TF-025. The Cloudflare and Gemini prompts are identical by design; only the generator differs. Keep this overlap in mind for later model comparisons.

The default model is `@cf/zai-org/glm-4.7-flash`. The pipeline calls Cloudflare Workers AI's OpenAI-compatible Chat Completions endpoint with thinking disabled. Without this setting, a four-tweet request exhausted its output tokens in reasoning and returned no tweet text. It requires a Cloudflare account ID as well as an API token with Workers AI access. The token is read from `CLOUDFLARE_API_TOKEN` or `Tool - English/keys.txt`; it is not saved in the code or output files. The account ID is discovered automatically when the token sees exactly one account, or it can be set with `CLOUDFLARE_ACCOUNT_ID` or `--account-id`.

From `GS Official` in PowerShell:

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r 'Tool - English\QWENDataGeneration\CloudflareWorkersAI\PromptDiversityV2\code\requirements.txt'
& $py -X utf8 'Tool - English\QWENDataGeneration\CloudflareWorkersAI\PromptDiversityV2\code\generate.py' validate
& $py -X utf8 'Tool - English\QWENDataGeneration\CloudflareWorkersAI\PromptDiversityV2\code\generate.py' generate
```

Repeat the `generate` command to resume. It sends independent requests for each workbook assignment, validates English tweets, rejects duplicate and near-duplicate text, and saves accepted records incrementally. It stops on a repeated rate limit or the default 200-request-per-UTC-day cap. On completion it writes `data/splits/test.jsonl` and `data/quality_report.json`. Use `status` to report current counts. No live requests are made by `validate` or `status`.
