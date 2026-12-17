# Gemini PromptDiversityV2

This isolated generator uses the authoritative `QWENDataGeneration/PromptDiversityV2/QWEN_Prompt_Diversity_Master_Bank.xlsx` and the same class instructions and prompt builder as the Qwen V2 generator. It selects TF-026 through TF-050 only: 250 English Original template assignments and 250 Russian template assignments for each of NoHide, Hide, and HideSmart. It requests four distinct English tweets per assignment, producing 1,000 per class and 4,000 base tweets. A separate `--language-eval` stage generates 300 more tweets: 100 each from Spanish, Ukrainian, and Chinese prompt assignments. These families are disjoint from Qwen V2 training families TF-001 through TF-025.

Each workbook assignment is a separate Gemini API request. Progress, request counts, and a pending-response journal are saved after each request. The script validates English output, rejects duplicates and near duplicates, enforces a model allowlist and a conservative daily request cap, and stops on free-tier quota errors. Repeating the same command resumes the same plan. Existing `Gemini/data` is not modified.

From `GS Official` in PowerShell:

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -X utf8 'Tool - English\QWENDataGeneration\Gemini\PromptDiversityV2\code\generate.py' validate
& $py -X utf8 'Tool - English\QWENDataGeneration\Gemini\PromptDiversityV2\code\generate.py' generate --model gemini-3.5-flash-lite --tweets-per-template 4 --seed 42 --requests-per-minute 5 --max-requests-per-day 200 --free-tier-confirmed
```

The API key is read from `GEMINI_API_KEY` or `Tool - English/keys.txt`; it is not saved in code or output. Run the same `generate` command again after the daily cap or API quota resets. With 1,000 assignments and a 200-request daily cap, completion takes at least five UTC days. When complete, the script writes `data/splits/test.jsonl` and `data/quality_report.json`. The V2 cross-generator evaluator automatically prefers this new Gemini held-out split over the older Gemini split when present.

To refresh the BERTweet comparison after all 4,000 Gemini tweets are complete:

```powershell
& $py -X utf8 'Tool - English\ModelCode\PromptDiversityV2\evaluationCode\evaluate_external_llms.py'
```
