# Cross-language evaluation

Run `run_evaluation.py` from the project root. By default it evaluates the two completed BERTweet checkpoints. `--models all` discovers all four when the DeBERTa checkpoints are complete. No training occurs.

The input directory is `../languestTestOutput`; all generated artifacts are placed under `../evalOut`. Excel file suffixes (01/02/03) are recorded as source variants, **not** asserted to be distinct prompting conditions. The available `Question ID` is used as a paired bootstrap cluster. The English files are the matched controls. Train and validation text hashes are checked before inference, and any exact overlaps are excluded.

Predictions are written atomically, one compressed Parquet shard per source workbook and model. Re-running the same command skips completed shards. `--analysis-only` rebuilds statistics and figures from existing shards. Use a different output directory after changing languages, sample limit, or seed; the saved configuration prevents accidental mixing. Four-class index order is checked against `ModelCode/shared/core.py` and training configuration rather than inferred from generic Hugging Face `LABEL_0` names.

The default threshold is 0.5. A validation-only threshold is also reported if a checkpoint has a `threshold.json`. ROC/AUPRC comparisons treat Russian prompting as positive for Russian-specific analyses; they measure prompt-language discrimination, not linguistic causation. Pooled and equal-language-weighted comparisons are reported. Missing or unmatched question IDs and absent source variants are disclosed in `evaluation_summary.md`.
