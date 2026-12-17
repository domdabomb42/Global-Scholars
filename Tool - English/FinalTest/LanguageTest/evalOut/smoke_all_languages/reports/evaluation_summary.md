# Cross-language evaluation

Models evaluated: BERTweet_4Class, BERTweet_Binary.
Predictions: 10 model–tweet records over 5 unique responses.

## Dataset

English workbooks provide the matched prompt-language control.
Source suffixes 01/02/03 are file variants; no independent prompting-condition metadata was found.
Missing language/variant files: none.
Malformed/missing responses: 0.
Exact train/validation text overlaps excluded: 0.
Duplicate response texts (retained when IDs differ): 0.

## Detection rates at threshold 0.5

- BERTweet_4Class, Arabic: 1 responses, rate 1.000, mean score 0.768.
- BERTweet_4Class, English: 1 responses, rate 1.000, mean score 0.999.
- BERTweet_4Class, Polish: 1 responses, rate 1.000, mean score 0.713.
- BERTweet_4Class, Russian: 1 responses, rate 1.000, mean score 0.968.
- BERTweet_4Class, Ukrainian: 1 responses, rate 1.000, mean score 0.588.
- BERTweet_Binary, Arabic: 1 responses, rate 1.000, mean score 0.644.
- BERTweet_Binary, English: 1 responses, rate 1.000, mean score 0.871.
- BERTweet_Binary, Polish: 1 responses, rate 1.000, mean score 0.629.
- BERTweet_Binary, Russian: 1 responses, rate 1.000, mean score 0.628.
- BERTweet_Binary, Ukrainian: 1 responses, rate 1.000, mean score 0.632.

## Specificity

- BERTweet_4Class, Russian_vs_English: AUROC 0.000, AUPRC 0.500, balanced accuracy 0.500.
- BERTweet_4Class, Russian_vs_Arabic: AUROC 1.000, AUPRC 1.000, balanced accuracy 0.500.
- BERTweet_4Class, Russian_vs_Polish: AUROC 1.000, AUPRC 1.000, balanced accuracy 0.500.
- BERTweet_4Class, Russian_vs_Ukrainian: AUROC 1.000, AUPRC 1.000, balanced accuracy 0.500.
- BERTweet_4Class, Russian_vs_other_foreign: AUROC 1.000, AUPRC 1.000, balanced accuracy 0.500.
- BERTweet_4Class, All_foreign_vs_English: AUROC 0.000, AUPRC 0.679, balanced accuracy 0.500.
- BERTweet_Binary, Russian_vs_English: AUROC 0.000, AUPRC 0.500, balanced accuracy 0.500.
- BERTweet_Binary, Russian_vs_Arabic: AUROC 0.000, AUPRC 0.500, balanced accuracy 0.500.
- BERTweet_Binary, Russian_vs_Polish: AUROC 0.000, AUPRC 0.500, balanced accuracy 0.500.
- BERTweet_Binary, Russian_vs_Ukrainian: AUROC 0.000, AUPRC 0.500, balanced accuracy 0.500.
- BERTweet_Binary, Russian_vs_other_foreign: AUROC 0.000, AUPRC 0.250, balanced accuracy 0.500.
- BERTweet_Binary, All_foreign_vs_English: AUROC 0.000, AUPRC 0.679, balanced accuracy 0.500.
Highest measured Russian-versus-other-foreign AUROC: BERTweet_4Class.
Highest measured foreign-versus-English AUROC: BERTweet_4Class.

## Statistical comparisons

- BERTweet_4Class, Russian_vs_Arabic: mean difference 0.200; Holm p=1; effect 1.000 (rank_biserial).
- BERTweet_4Class, Russian_vs_Polish: mean difference 0.255; Holm p=1; effect 1.000 (rank_biserial).
- BERTweet_4Class, Russian_vs_Ukrainian: mean difference 0.380; Holm p=1; effect 1.000 (rank_biserial).
- BERTweet_Binary, Russian_vs_Arabic: mean difference -0.016; Holm p=1; effect -1.000 (rank_biserial).
- BERTweet_Binary, Russian_vs_Polish: mean difference -0.001; Holm p=1; effect -1.000 (rank_biserial).
- BERTweet_Binary, Russian_vs_Ukrainian: mean difference -0.005; Holm p=1; effect -1.000 (rank_biserial).
- BERTweet_4Class_vs_BERTweet_Binary, same_tweets: mean difference 0.126; Holm p=0.875; effect 0.913 (paired_standardized_mean).

## Interpretation limits

These analyses measure discrimination of prompt languages. They do not establish detection of Russian linguistic structures.
Tweet IDs are workbook-and-row surrogate IDs because no platform tweet ID was present.
LLM artifacts, prompt wording, topic balance, source-file differences, and generation procedures may explain differences.
Question IDs are used for clustered bootstrapping; missing IDs weaken paired inference.
No threshold was fitted on cross-language test data. The main detection threshold is 0.5.
