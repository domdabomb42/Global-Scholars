# Gemini matched-tweet experiment

The Gemini generator uses the four source prompt datasets and reproduces the Qwen topic, class, split, and source-prompt-variant plan for seed 42. It writes only under `QWENDataGeneration/Gemini`. At the default, each class has 70 train topics, 15 validation topics, and 15 test topics, with ten tweets per topic. Two topics of the same class and split are combined into a 20-tweet request when possible; the final odd topic in validation/test uses a ten-tweet request. Each generated row has the Qwen JSONL fields plus `generator`, `model_version`, and `generation_batch_id`.

The official `google-genai` SDK reads `GEMINI_API_KEY` from the current environment. The key is never saved in plans, outputs, or logs. The default model is `gemini-3.5-flash-lite`, listed by Google with free-tier pricing. **The SDK cannot verify whether your project has paid billing enabled.** Check the key's project in Google AI Studio, and pass `--free-tier-confirmed` only if it is on the Free tier with paid billing disabled. This flag is required for every generation run. The generator checks model availability, defaults to five requests per minute and a conservative 200-request-per-UTC-day cap, backs off on transient errors, and stops with saved progress on quota exhaustion. The default plan needs about 204 successful requests before retries, so expect to resume after a quota reset with the default cap.

## PowerShell setup

Run from `GS Official`, in the same PowerShell session as the generation command. The secure prompt keeps the key out of command history and terminal echo:

```powershell
$secureKey = Read-Host 'Gemini API key' -AsSecureString
$keyPtr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secureKey)
try { $env:GEMINI_API_KEY = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($keyPtr) } finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($keyPtr) }
```

The SDK is already installed in this workspace's root `.venv`. On another environment, install it with:

```powershell
.\.venv\Scripts\python.exe -m pip install -r 'Tool - English\QWENDataGeneration\Gemini\code\requirements.txt'
```

## Generate and resume

```powershell
.\.venv\Scripts\python.exe 'Tool - English\QWENDataGeneration\Gemini\code\generate.py' --model gemini-3.5-flash-lite --batch-size 20 --seed 42 --free-tier-confirmed
```

Run the **same command** to resume. A successful response is checkpointed before validation and acceptance, and completed rows are flushed to disk. An interrupted run replays the pending response and skips committed tweets. The `progress.json` file counts requests conservatively, including ambiguous failures. Generated classes and splits remain separate from the Qwen data.

If the key is available and free-tier billing is confirmed, this isolated live smoke command generates **five real tweets per class**:

```powershell
.\.venv\Scripts\python.exe 'Tool - English\QWENDataGeneration\Gemini\code\generate.py' --smoke --free-tier-confirmed
```

## Eight transfer experiments

Run `ModelCode/BERTweetBinaryQWEN/code/cross_generator_experiments.py --experiment N` after both full Qwen and Gemini splits exist. The runner starts each new model from the cached original `vinai/bertweet-base` weights. Experiments 3 and 4 reuse the existing ChatGPT-trained binary checkpoint, excluding test topics and near duplicates already seen in its original train/validation data. All other experiments exclude overlapping topic/request groups and exact/near-duplicate text between training, validation, and test. Outputs go to `ModelCode/BERTweetBinaryQWEN/cross_generator_experiments/experiment_N`.

| N | Training data | Test data |
|---:|---|---|
| 1 | Qwen | Gemini |
| 2 | Gemini | Qwen |
| 3 | Original ChatGPT checkpoint | Gemini |
| 4 | Original ChatGPT checkpoint | Qwen |
| 5 | Qwen + Gemini | Held-out ChatGPT |
| 6 | ChatGPT + Qwen | Gemini |
| 7 | ChatGPT + Gemini | Qwen |
| 8 | Qwen + Gemini | Held-out Qwen, Gemini, and a size-matched ChatGPT topic sample; each test source weighted one-third |

For 5–8, the default `--size-mode both` trains a full combined model and a second model with roughly the same training-row count as a single-generator run, balanced by source and four-class label. It writes `size_comparison.csv`. Exact group sizes can prevent a mathematically exact match; the audit records the actual counts. Each run reports accuracy, precision, recall, macro F1, AUROC, AUPRC, confusion matrix, per-class detection, bootstrap intervals, and ROC/PR plots. No held-out test set is used for model or threshold selection.

Commands from `GS Official` (run each line separately; 5–8 each run full and equal-size variants):

```powershell
.\.venv\Scripts\python.exe 'Tool - English\ModelCode\BERTweetBinaryQWEN\code\cross_generator_experiments.py' --experiment 1
.\.venv\Scripts\python.exe 'Tool - English\ModelCode\BERTweetBinaryQWEN\code\cross_generator_experiments.py' --experiment 2
.\.venv\Scripts\python.exe 'Tool - English\ModelCode\BERTweetBinaryQWEN\code\cross_generator_experiments.py' --experiment 3
.\.venv\Scripts\python.exe 'Tool - English\ModelCode\BERTweetBinaryQWEN\code\cross_generator_experiments.py' --experiment 4
.\.venv\Scripts\python.exe 'Tool - English\ModelCode\BERTweetBinaryQWEN\code\cross_generator_experiments.py' --experiment 5
.\.venv\Scripts\python.exe 'Tool - English\ModelCode\BERTweetBinaryQWEN\code\cross_generator_experiments.py' --experiment 6
.\.venv\Scripts\python.exe 'Tool - English\ModelCode\BERTweetBinaryQWEN\code\cross_generator_experiments.py' --experiment 7
.\.venv\Scripts\python.exe 'Tool - English\ModelCode\BERTweetBinaryQWEN\code\cross_generator_experiments.py' --experiment 8
```

Offline smoke tests passed for the Gemini plan, SDK request schema, parsing, mocked generation/resumption, leakage filtering, and BERTweet tokenizer/data loading. The live Gemini smoke test generated five tweets per class with `gemini-3.5-flash-lite`; all 20 loaded in the BERTweet tokenizer. The API key was used only as a temporary environment variable.

Experiment 8 evaluates a Qwen+Gemini checkpoint on held-out Qwen, Gemini, and ChatGPT data for each size variant. ChatGPT's evaluation rows are a seeded selection of complete held-out topic groups, sized as closely as possible to the average Qwen and Gemini test counts. Training is screened against the entire original ChatGPT test split before this selection, preserving the leakage boundary. Primary metrics are the unweighted mean of Qwen, Gemini, and ChatGPT test-source metrics (one-third each), with separate per-source results and an unweighted pooled comparison. The aggregate confusion matrix is normalized to fractions before source averaging.

If Gemini reaches its free-tier request cap before all 4,000 tweets are generated, experiment 8 can use a frozen partial snapshot. The command below copies only complete Gemini topic batches into `Gemini/data/partial_splits`, preserving their preassigned train/validation/test labels. Repeating it reuses the same snapshot even if generation later resumes. The leakage audit records row counts and data fingerprints and refuses to reuse a model with changed inputs.

```powershell
.\.venv\Scripts\python.exe 'Tool - English\ModelCode\BERTweetBinaryQWEN\code\cross_generator_experiments.py' --experiment 8 --size-mode full --allow-incomplete-gemini
```

After experiment 8 has a checkpoint, evaluate 20-tweet pools with the same prompt condition and 20 different topics and batch prompts in each pool. Each pool draws seven Qwen, seven Gemini, and six ChatGPT tweets. The binary prediction thresholds the mean of 20 non-Original probabilities at 0.5. Results, the selected tweet IDs, and pooled scores are saved beside the experiment 8 checkpoint; no tweet text is copied into prediction artifacts.

```powershell
.\.venv\Scripts\python.exe 'Tool - English\ModelCode\BERTweetBinaryQWEN\code\pool_evaluation.py'
```
