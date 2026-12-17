# Daily API generation

Put the three keys in `Tool - English/keys.txt` as `Groq: ...`, `Cloudfare: ...` (or `Cloudflare: ...`), and `Gemini: ...`. Do not put keys on the command line. The generators read this file directly; environment variables take precedence when set.

From `GS Official` in PowerShell, check the workbook selections without API requests:

```powershell
.\.venv\Scripts\python.exe -X utf8 'Tool - English\QWENDataGeneration\run_daily.py' --check
```

Run all three generators toward **4,300 tweets each** by typing `generate` in PowerShell, or use the direct command:

```powershell
.\.venv\Scripts\python.exe -X utf8 'Tool - English\QWENDataGeneration\run_daily.py'
```

The runner processes Groq, Cloudflare Workers AI, then Gemini. For each provider, it works on a separate 300-tweet prompt-language test set and the original 4,000-tweet plan (1,000 Original, 1,000 NoHide, 1,000 Hide, 1,000 HideSmart). The language set contains exactly 100 Spanish, 100 Ukrainian, and 100 Chinese prompts, with 100 tweets per class across the three languages. All generated tweet text is English. Original has no non-English prompt assignment in the workbook.

The runner has no local daily request cap. It generates the language set and then the base set for each provider until assignments finish or the API rate limit or quota stops requests. It continues with the next provider if one stops. Request pacing and bounded retries still apply. Rerunning reads saved progress and skips completed assignments. After both stages finish, the combined file is `data/splits/all_4300.jsonl` in that provider's `PromptDiversityV2` folder. The original 4,000-tweet plans and saved tweets remain intact.

Groq and Cloudflare use Russian prompts for NoHide, Hide, and HideSmart and English Original controls. Groq uses TF-001 through TF-025. Cloudflare and Gemini use TF-026 through TF-050 and share workbook prompt assignments. Cloudflare's token currently sees one account, so its account ID is discovered automatically. To select a specific account if that changes, set `CLOUDFLARE_ACCOUNT_ID` in the shell.
