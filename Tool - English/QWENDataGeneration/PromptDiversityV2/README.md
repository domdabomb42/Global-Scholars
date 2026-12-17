# Qwen prompt-diversity V2

This experiment reads the unmodified `QWEN_Prompt_Diversity_Master_Bank.xlsx` in this folder. The workbook is the sole source of the 2,500 task templates and 4,250 assignments. Generation uses the locally installed Ollama model `qwen3.5:4b` and does not call an external generation service.

The primary dataset contains 25,000 requested English tweets (10,000 Original, 5,000 each NoHide, Hide, HideSmart). A separate 3,250-tweet prompt-language evaluation uses TF-026 through TF-050. The verified 13-tweet smoke sample is under `smokeTestsCanonical`; full-run progress is tracked in `data\progress.json`.

## PowerShell: generation

Run from `GS Official` with Ollama running and `qwen3.5:4b` installed. The second line verifies workbook counts and prompt languages. The third line generates all 28,250 requested tweets. Repeat that exact third line to resume; it verifies the saved plan and skips successful batches. The last line checks counts, leakage, duplicates, and output language and writes the Parquet splits.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -X utf8 'Tool - English\QWENDataGeneration\PromptDiversityV2\generationCode\run.py' validate
& $py -X utf8 'Tool - English\QWENDataGeneration\PromptDiversityV2\generationCode\run.py' generate --dataset all --batch-size 10 --seed 42
& $py -X utf8 'Tool - English\QWENDataGeneration\PromptDiversityV2\generationCode\finalize.py'
```

The generator saves JSONL records as it goes, plus `generation_plan.json`, `progress.json`, and a pending-response journal. All data stay under this V2 folder. The primary Parquet files are `data\primaryEnglish\splits\train.parquet`, `validation.parquet`, and `test.parquet`; the separate language evaluation is `data\promptLanguageEvaluation\evaluation.parquet`.

## PowerShell: training and evaluation

Run these after `finalize.py` succeeds. Each training command runs three learning rates at seed 42, saving the checkpoint with the lowest validation loss. Training evaluates and saves model-only checkpoints every 100 optimizer steps, stops after three validation evaluations without at least 0.001 loss improvement, and runs at most five epochs. Training samples 10,000 Original plus 3,334 NoHide, 3,333 Hide, and 3,333 HideSmart exposures per epoch. No multilingual evaluation tweet is read by the trainer.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -X utf8 'Tool - English\ModelCode\PromptDiversityV2\trainingCode\train.py' --model BERTweet --learning-rates '1e-5,2e-5,3e-5' --seeds 42 --max-epochs 5 --eval-steps 100 --patience 3 --early-stopping-threshold 0.001
& $py -X utf8 'Tool - English\ModelCode\PromptDiversityV2\trainingCode\train.py' --model DeBERTa --learning-rates '1e-5,2e-5,3e-5' --seeds 42 --max-epochs 5 --eval-steps 100 --patience 3 --early-stopping-threshold 0.001
& $py -X utf8 'Tool - English\ModelCode\PromptDiversityV2\evaluationCode\evaluate.py' --model both --checkpoint best_loss
```

The last command scores both the held-out primary test split and the separate multilingual split. It writes individual metrics, group breakdowns, predictions without tweet text, and `evaluationOutput\comparison.csv`. It also derives the nondefault thresholds from primary English validation only. Multilingual evaluation labels Russian prompting positive and English, Spanish, Ukrainian, and Chinese prompting negative.

Pool every completed run and checkpoint with:

```powershell
$py = '.\.venv\Scripts\python.exe'
foreach ($model in @('BERTweet','DeBERTa')) {
    foreach ($rate in @('1e-05','2e-05','3e-05')) {
        & $py -X utf8 'Tool - English\ModelCode\PromptDiversityV2\poolingCode\evaluate_pools.py' --model $model --run "lr_${rate}_seed_42" --checkpoint best_loss
    }
}
```

Pool results are under `ModelCode\PromptDiversityV2\evaluationOutput\pooling`. Pool membership is disjoint within each size, language, and mixture cell. The same tweet can appear in separate cells; no cross-cell confidence interval is reported.

## One command: resume, train BERTweet, and run every evaluation

From `GS Official`, run:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File '.\Tool - English\QWENDataGeneration\PromptDiversityV2\run_bertweet_after_generation.ps1'
```

This resumes the saved Qwen plan (seed 42, batch size 10), finalizes the 28,250 records, unloads Qwen from Ollama to free GPU memory, trains only BERTweet binary at the three configured learning rates, and runs held-out tweet evaluation, Russian-versus-other-language evaluation, pooling, and cross-generator evaluation. Each stage stops on failure.

The cross-generator comparison uses the held-out Gemini test split, falling back to its frozen partial snapshot if full Gemini generation is incomplete. ChatGPT rows come from the existing held-out `ModelCode\splits\test.csv`, with its four original spreadsheet/CSV source files verified. It removes entire external generation groups when their text is exact or near-duplicate of a V2 training or validation tweet. Reports include full-source metrics and matched samples with the same number of tweets from each class and generator. Results are under `ModelCode\PromptDiversityV2\externalEvaluation\BERTweet`.

## Runtime estimate

On the present machine, two warmed 10-tweet local Qwen requests took 4.8 and 4.6 seconds; the 13 single-tweet smoke requests took 17 seconds total. At batch size 10, the full plan is 2,500 primary batches plus 3,250 single-tweet evaluation requests. That projects roughly 4.5 hours before varied prompt lengths, invalid-output retries, and disk overhead. Budget **5–10 hours** for full generation. The model must remain available in Ollama throughout.

Training time is less well calibrated because the safe smoke test ran only two optimizer steps per architecture. A rough planning range on this 6 GiB GPU is **3–9 hours for the three BERTweet learning rates** and **6–18 hours for the three DeBERTa learning rates**. Early stopping can shorten either grid. The first full epoch will give a better estimate.
