# Five-class combined tweet classifiers

`train_evaluate_five_class.py` extends the [combined four-class runner](../PromptDiversityV2/train_evaluate_four_class.py) with `AuthenticAmerican`, using the 5,000 filtered [US Election 2020 Tweets](https://www.kaggle.com/datasets/manchunhui/us-election-2020-tweets) in `../../AuthenticTweets/election2020_sample_5000.jsonl`. The other trained labels are `Original`, `NoHide`, `Hide`, and `HideSmart`. `otherLanguages` remains an evaluation-only rejection class.

The four generated-tweet splits are reused unchanged. Election tweet accounts are assigned wholly to train, validation, or test using seed 42, targeting 70/15/15 by tweet count. This account-level split includes tweets tagged `inference_1000` for the separate four-class inference experiment.

Before training or evaluation, `text_cleaning.py` applies the same preprocessing to all five classes and `otherLanguages`: explicit retweets are excluded, leftover `RT @user:` prefixes are stripped, URLs and usernames are removed, hashtag words are kept without `#`, and all whitespace becomes single spaces. The original election sample remains unchanged. Cleaned texts shared across splits or classes are excluded from all affected splits; in the current sample this removes three election tweets. Changing the cleaning code changes the run identifier, so checkpoints from the earlier raw-text experiment are not reused.

BERTweet (`vinai/bertweet-base`), DeBERTa (`microsoft/deberta-v3-base`), and mBERT (`google-bert/bert-base-multilingual-cased`) each train for **three epochs**, in that order. The learning rate is 2e-5, sequence length 128, and effective batch size 32. The run saves checkpoints, test and `otherLanguages` predictions, and metrics under `run/`. A completed model is skipped when rerunning the same command.

To train only mBERT for at most five epochs, stopping after two consecutive validation epochs without macro F1 improvement:

```powershell
.\.venv\Scripts\python.exe -X utf8 'Tool - English\ModelCode\5class\train_evaluate_five_class.py' --model mBERT --epochs 5 --early-stopping-patience 2
```

This evaluates and saves at each epoch, restores the best validation checkpoint, then runs the test and `otherLanguages` evaluations. The early-stopping run has its own output directory.

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -X utf8 'Tool - English\ModelCode\5class\train_evaluate_five_class.py'
```

For a two-step-per-model check:

```powershell
.\.venv\Scripts\python.exe -X utf8 'Tool - English\ModelCode\5class\train_evaluate_five_class.py' --smoke
```

To audit election versus generated tweet overlap and fit lightweight five-class shortcut baselines without training transformers:

```powershell
.\.venv\Scripts\python.exe -X utf8 'Tool - English\ModelCode\5class\check_authentic_leakage.py'
```

The audit uses the cleaned, account/task-family separated train and test splits. It checks exact and near-text overlap, then fits scikit-learn logistic regression on length, formatting, their combination, word and character TF-IDF, and content-word/topic features with heuristic names. It prints test accuracy and macro F1 and writes `leakage_baselines_report.json`, including per-class metrics and strongest positive and negative features. `--smoke` fits 100 train and 40 test rows per class for a quick code check. High baseline scores indicate potential source shortcuts, not copied text or proof of authorship. Formatting features for links, mentions, hashtags, and newlines are retained in the report for auditing but should be zero after cleaning.

The election sample is a short time window from a partial download and has no verified human-authorship labels. The model can learn source, date, topic, or style differences. `AuthenticAmerican` predictions do not establish authorship or nationality. See [sample documentation](../../AuthenticTweets/README.md).
