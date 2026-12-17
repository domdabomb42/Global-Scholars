# Cross-language evaluation

Models evaluated: BERTweet_4Class, BERTweet_Binary.
Predictions: 250 model–tweet records over 125 unique responses.

## Dataset

English workbooks provide the matched prompt-language control.
Source suffixes 01/02/03 are file variants; no independent prompting-condition metadata was found.
Missing language/variant files: none.
Malformed/missing responses: 0.
Exact train/validation text overlaps excluded: 0.
Duplicate response texts (retained when IDs differ): 15.

## Detection rates at threshold 0.5

- BERTweet_4Class, Arabic: 25 responses, rate 0.920, mean score 0.812.
- BERTweet_4Class, English: 25 responses, rate 1.000, mean score 0.909.
- BERTweet_4Class, Polish: 25 responses, rate 0.960, mean score 0.807.
- BERTweet_4Class, Russian: 25 responses, rate 0.960, mean score 0.870.
- BERTweet_4Class, Ukrainian: 25 responses, rate 0.960, mean score 0.824.
- BERTweet_Binary, Arabic: 25 responses, rate 1.000, mean score 0.632.
- BERTweet_Binary, English: 25 responses, rate 1.000, mean score 0.721.
- BERTweet_Binary, Polish: 25 responses, rate 1.000, mean score 0.627.
- BERTweet_Binary, Russian: 25 responses, rate 1.000, mean score 0.631.
- BERTweet_Binary, Ukrainian: 25 responses, rate 1.000, mean score 0.659.

## Specificity

- BERTweet_4Class, Russian_vs_English: AUROC 0.386, AUPRC 0.424, balanced accuracy 0.480.
- BERTweet_4Class, Russian_vs_Arabic: AUROC 0.595, AUPRC 0.610, balanced accuracy 0.520.
- BERTweet_4Class, Russian_vs_Polish: AUROC 0.662, AUPRC 0.668, balanced accuracy 0.500.
- BERTweet_4Class, Russian_vs_Ukrainian: AUROC 0.552, AUPRC 0.518, balanced accuracy 0.500.
- BERTweet_4Class, Russian_vs_other_foreign: AUROC 0.603, AUPRC 0.319, balanced accuracy 0.507.
- BERTweet_4Class, All_foreign_vs_English: AUROC 0.332, AUPRC 0.706, balanced accuracy 0.475.
- BERTweet_Binary, Russian_vs_English: AUROC 0.093, AUPRC 0.331, balanced accuracy 0.500.
- BERTweet_Binary, Russian_vs_Arabic: AUROC 0.400, AUPRC 0.491, balanced accuracy 0.500.
- BERTweet_Binary, Russian_vs_Polish: AUROC 0.498, AUPRC 0.582, balanced accuracy 0.500.
- BERTweet_Binary, Russian_vs_Ukrainian: AUROC 0.413, AUPRC 0.455, balanced accuracy 0.500.
- BERTweet_Binary, Russian_vs_other_foreign: AUROC 0.437, AUPRC 0.247, balanced accuracy 0.500.
- BERTweet_Binary, All_foreign_vs_English: AUROC 0.104, AUPRC 0.632, balanced accuracy 0.500.
Highest measured Russian-versus-other-foreign AUROC: BERTweet_4Class.
Highest measured foreign-versus-English AUROC: BERTweet_4Class.

## Statistical comparisons

- BERTweet_4Class, Russian_vs_Arabic: mean difference 0.058; Holm p=1; effect 0.244 (paired_standardized_mean).
- BERTweet_4Class, Russian_vs_Polish: mean difference 0.064; Holm p=0.222; effect 0.260 (paired_standardized_mean).
- BERTweet_4Class, Russian_vs_Ukrainian: mean difference 0.047; Holm p=0.548; effect 0.363 (paired_standardized_mean).
- BERTweet_Binary, Russian_vs_Arabic: mean difference -0.001; Holm p=0.548; effect -0.075 (paired_standardized_mean).
- BERTweet_Binary, Russian_vs_Polish: mean difference 0.004; Holm p=1; effect 0.228 (paired_standardized_mean).
- BERTweet_Binary, Russian_vs_Ukrainian: mean difference -0.028; Holm p=1; effect -0.268 (paired_standardized_mean).
- BERTweet_4Class_vs_BERTweet_Binary, same_tweets: mean difference 0.190; Holm p=4.9e-15; effect 1.060 (paired_standardized_mean).

## Interpretation limits

These analyses measure discrimination of prompt languages. They do not establish detection of Russian linguistic structures.
Tweet IDs are workbook-and-row surrogate IDs because no platform tweet ID was present.
LLM artifacts, prompt wording, topic balance, source-file differences, and generation procedures may explain differences.
Question IDs are used for clustered bootstrapping; missing IDs weaken paired inference.
No threshold was fitted on cross-language test data. The main detection threshold is 0.5.
