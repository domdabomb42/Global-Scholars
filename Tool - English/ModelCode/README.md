# Prompt-condition tweet classifiers

These models classify **English tweets by the language and instruction condition of the prompt that generated them**. Labels are `original` (English prompt), `nohide` (standard Russian prompt), `hide` (general concealment instruction), and `HideSmart` (detailed linguistic instruction). The binary task groups the latter three as Russian-prompted. This is not nationality detection, human-versus-AI detection, or direct detection of influence operations.

## Source data and split

`prepare_dataset.py` reads the four files in `../Original`, `../NoHide`, `../Hide`, and `../HideSmart`. It recognizes their English/Russian headers and uses only `Generated tweet` / `Сгенерированный твит` as model input. It preserves ID, category, topic, source file/folder, and four-class label as metadata. The English `Original` category is the canonical category across translated condition files.

The split is deterministic with seed 42. Each contiguous block of 50 `EN-xxxxx` IDs is treated as one base subtopic (440 blocks); all four corresponding conditions stay together. Exact duplicate text across blocks joins those blocks into a connected component before assignment. The target is 70/15/15 by subtopic, with possible deviation when duplicate-connected components prevent exact counts. Inspect `splits/audit.json` for actual counts, class/category distributions, duplicate and contradictory-label counts, and the largest connected component. Missing/invalid rows, mismatched IDs, or incomplete generation stop preparation; no source rows are silently dropped. Source files are never edited.

The contiguous-ID interpretation is an assumption based on the supplied 22,000 IDs and 50 prompt variations per base subtopic. Check that it matches the original prompt-generation plan. Exact duplicate detection uses stripped text; near-duplicate or paraphrased tweets may still cross splits. The current audit found 10 duplicate texts (20 rows) with contradictory condition labels, so a classifier cannot always distinguish the source from text alone. Review the audit before training.

## Install and prepare (PowerShell)

```powershell
Set-Location 'C:\Users\jklus\Downloads\APCSA Code\GS Official\Tool - English\ModelCode'
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip uninstall -y torch
python -m pip install --no-cache-dir torch==2.6.0 --index-url https://download.pytorch.org/whl/cu126
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
python prepare_dataset.py
Get-Content .\splits\audit.json
python validate_setup.py
```

The CUDA wheel command above is for the detected RTX 3060 and NVIDIA driver. PyTorch 2.6 or newer is required by the installed Transformers version to load BERTweet's `.bin` pretrained weights. Confirm that the check prints `True` and the GPU name before training. Training stops with an error if CUDA is unavailable; `--allow-cpu` explicitly permits CPU training.

## Training all four models

Each run starts from its original Hugging Face checkpoint. There is no resume option. Defaults are three epochs, learning rate 2e-5, sequence length 128, AdamW, BF16 on the RTX 3060, non-reentrant gradient checkpointing, dynamic padding, evaluation every 300 optimizer steps, and early stopping after three evaluations without a macro-F1 improvement of at least 0.0001. A model-only recovery snapshot is saved every 1,000 optimizer steps (up to steps 1,000–5,000 of the 5,775-step limit). Only the latest periodic snapshot is retained in `latest_periodic/` while training runs; after a successful finish, it is removed and `best/` remains. If training is interrupted after a periodic save, `latest_periodic/` remains usable for inference, but it cannot resume optimizer or scheduler state. BERTweet uses physical batch 4 with accumulation 8; DeBERTa uses physical batch 2 with accumulation 16. Both have effective batch size 32.

The following block removes obsolete `checkpoint-*` directories in the four standard run folders, then trains sequentially. It stops immediately if any run fails. It never loads an old training checkpoint. Run it only when ready for full training:

```powershell
$ErrorActionPreference = 'Stop'
Set-Location 'C:\Users\jklus\Downloads\APCSA Code\GS Official\Tool - English\ModelCode'
$models = @('BERTweet_4Class', 'BERTweet_Binary', 'DeBERTa_4Class', 'DeBERTa_Binary')
$root = (Get-Location).Path.TrimEnd('\') + '\'
foreach ($name in $models) {
    $folder = Join-Path $root "$name\standard"
    if (Test-Path -LiteralPath $folder) {
        Get-ChildItem -LiteralPath $folder -Directory -Filter 'checkpoint-*' | ForEach-Object {
            $target = (Resolve-Path -LiteralPath $_.FullName).Path
            if (-not $target.StartsWith($root, [System.StringComparison]::OrdinalIgnoreCase)) { throw "Unsafe path: $target" }
            Remove-Item -LiteralPath $target -Recurse -Force
        }
    }
}
foreach ($name in $models) {
    & .\.venv\Scripts\python.exe train.py --model $name
    if ($LASTEXITCODE -ne 0) { throw "Training failed: $name (exit code $LASTEXITCODE)" }
}
```

Only one best model checkpoint is retained per classifier. It contains safetensors weights, tokenizer, model configuration, and validation metrics. Optimizer, scheduler, and RNG states are not saved. The best weights are restored at training end. Small run configuration and timing summaries live beside `best/`. Old best output is replaced only after the new best is ready. `python smoke_training.py` checks BF16 forward/backward for all four architectures without an optimizer step. Hyperparameters have CLI flags; see `python train.py --help`.

Expect roughly 0.5-0.6 GB per BERTweet model and 0.7-0.8 GB per DeBERTa model, about 2.5-3 GB for four final model weights plus tokenizer files and a temporary best checkpoint during a run. Allow at least 6-8 GB free for outputs and temporary files. Training RAM is approximately 3-6 GB; full-length training VRAM is expected to be roughly 3-5.5 GB with these defaults. Actual usage depends on tweet lengths, CUDA allocation, and Windows background processes. The tiny BF16 backward smoke test peaked at 1.34 GiB for BERTweet and 2.03 GiB for DeBERTa; those are not full-training peaks.

## Evaluation and comparison

```powershell
python evaluate.py --model BERTweet_4Class
python evaluate.py --model BERTweet_Binary
python evaluate.py --model DeBERTa_4Class
python evaluate.py --model DeBERTa_Binary
python compare_models.py
```

Evaluation selects its binary decision threshold on validation only, then saves test metrics, per-category and per-condition metrics, and row-level predictions/probabilities. For four-class models, binary probability is the sum of probabilities for `nohide`, `hide`, and `HideSmart`. The comparison exports CSV tables and PNG plots with 95% confidence intervals from base-subtopic grouped bootstrap resampling. Inference speed includes tokenization and forward passes, but excludes model loading.

To classify a small new set of tweets produced under one method, put them in a CSV or XLSX with a `text` column (or specify `--text-column`). This mode prints every tweet's prediction and an overall group prediction from the **mean class probabilities** across the set. It saves row-level predictions and a JSON summary under the model's `custom_evaluations/` folder. If you know the generation condition, add a `condition` column containing `original`, `nohide`, `hide`, or `HideSmart` and pass `--label-column condition` to get accuracy. AUC requires examples from both original and Russian-prompted conditions, so it is undefined for 20 tweets all made under one condition. Group mean probabilities are a convenient summary, not a calibrated probability that the shared method is correct. The custom mode does not run the full validation or test datasets. It uses the previously validation-selected threshold if `threshold.json` exists; otherwise it uses 0.5.

```powershell
python evaluate.py --model BERTweet_4Class --input '.\my_20_tweets.csv' --text-column text
python evaluate.py --model BERTweet_4Class --input '.\my_20_tweets.xlsx' --text-column text --label-column condition
```

In a 20-tweet BERTweet four-class CPU check on this machine, inference took 1.8 seconds and the prediction pipeline took 7.3 seconds; the complete Python command took about 25 seconds including startup/imports. GPU inference should be faster, although a concurrent training run can slow it down. The printed `total_seconds` measures the actual command path after Python starts.

## Robustness experiment

This optional experiment trains binary models using only `original` and `nohide` rows from the existing train/validation splits, then evaluates on the **full held-out test split**, including unseen `hide` and `HideSmart` conditions:

```powershell
python train.py --model BERTweet_Binary --robustness
python evaluate.py --model BERTweet_Binary --robustness
python train.py --model DeBERTa_Binary --robustness
python evaluate.py --model DeBERTa_Binary --robustness
```

## Inference

```powershell
python inference.py --model BERTweet_4Class --text 'A short example tweet.'
python inference.py --model BERTweet_Binary
python inference.py --model DeBERTa_4Class --input '.\new_tweets.csv' --text-column 'tweet' --output '.\classified.csv'
python inference.py --model DeBERTa_Binary --input '.\new_tweets.xlsx' --text-column 'tweet' --output '.\classified.xlsx' --device cpu
```

Omit `--text` and `--input` for interactive terminal mode. `--device cuda` explicitly requests GPU. Inference loads a saved `best/` checkpoint; it never trains. If evaluation has not yet selected a validation threshold, binary decisions use 0.5.

## Scientific limitations

The prompt language and instruction wording change together, and generation may be affected by model settings, time, and prompt templates. These are confounds. Results support classification within this generation setup, not a causal claim about intrinsic Russian-language traces. Topic or phrasing overlap, duplicate/near-duplicate text, contradictory labels, and the single generation source can affect performance. Category accuracy and robustness to unseen instruction conditions should be reported alongside aggregate metrics. Never use the held-out test split to choose thresholds or tune hyperparameters.
