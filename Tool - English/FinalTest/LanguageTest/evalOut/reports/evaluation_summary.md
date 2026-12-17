# Cross-language evaluation

Models evaluated: BERTweet_4Class, BERTweet_Binary.
Predictions: 39,000 model–tweet records over 19,500 unique responses.

## Dataset

English workbooks provide the matched prompt-language control.
Source suffixes 01/02/03 are file variants; no independent prompting-condition metadata was found.
Missing language/variant files: none.
Malformed/missing responses: 0.
Exact train/validation text overlaps excluded: 0.
Duplicate response texts (retained when IDs differ): 404.

## Detection rates at threshold 0.5

- BERTweet_4Class, Arabic: 3,900 responses, rate 0.848, mean score 0.756.
- BERTweet_4Class, English: 3,900 responses, rate 0.844, mean score 0.756.
- BERTweet_4Class, Polish: 3,900 responses, rate 0.865, mean score 0.779.
- BERTweet_4Class, Russian: 3,900 responses, rate 0.857, mean score 0.771.
- BERTweet_4Class, Ukrainian: 3,900 responses, rate 0.850, mean score 0.766.
- BERTweet_Binary, Arabic: 3,900 responses, rate 0.963, mean score 0.635.
- BERTweet_Binary, English: 3,900 responses, rate 0.977, mean score 0.647.
- BERTweet_Binary, Polish: 3,900 responses, rate 0.961, mean score 0.627.
- BERTweet_Binary, Russian: 3,900 responses, rate 0.968, mean score 0.643.
- BERTweet_Binary, Ukrainian: 3,900 responses, rate 0.958, mean score 0.640.

## Specificity

- BERTweet_4Class, Russian_vs_English: AUROC 0.526, AUPRC 0.521, balanced accuracy 0.506.
- BERTweet_4Class, Russian_vs_Arabic: AUROC 0.523, AUPRC 0.524, balanced accuracy 0.504.
- BERTweet_4Class, Russian_vs_Polish: AUROC 0.499, AUPRC 0.514, balanced accuracy 0.496.
- BERTweet_4Class, Russian_vs_Ukrainian: AUROC 0.503, AUPRC 0.501, balanced accuracy 0.503.
- BERTweet_4Class, Russian_vs_other_foreign: AUROC 0.508, AUPRC 0.259, balanced accuracy 0.501.
- BERTweet_4Class, All_foreign_vs_English: AUROC 0.520, AUPRC 0.807, balanced accuracy 0.505.
- BERTweet_Binary, Russian_vs_English: AUROC 0.460, AUPRC 0.480, balanced accuracy 0.496.
- BERTweet_Binary, Russian_vs_Arabic: AUROC 0.525, AUPRC 0.520, balanced accuracy 0.503.
- BERTweet_Binary, Russian_vs_Polish: AUROC 0.554, AUPRC 0.548, balanced accuracy 0.504.
- BERTweet_Binary, Russian_vs_Ukrainian: AUROC 0.514, AUPRC 0.502, balanced accuracy 0.505.
- BERTweet_Binary, Russian_vs_other_foreign: AUROC 0.531, AUPRC 0.267, balanced accuracy 0.504.
- BERTweet_Binary, All_foreign_vs_English: AUROC 0.436, AUPRC 0.776, balanced accuracy 0.493.
Highest measured Russian-versus-other-foreign AUROC: BERTweet_Binary.
Highest measured foreign-versus-English AUROC: BERTweet_4Class.

## Statistical comparisons

- BERTweet_4Class, Russian_vs_Arabic: mean difference 0.015; Holm p=0.000593; effect 0.049 (paired_standardized_mean).
- BERTweet_4Class, Russian_vs_Polish: mean difference -0.008; Holm p=0.134; effect -0.026 (paired_standardized_mean).
- BERTweet_4Class, Russian_vs_Ukrainian: mean difference 0.005; Holm p=0.613; effect 0.016 (paired_standardized_mean).
- BERTweet_Binary, Russian_vs_Arabic: mean difference 0.008; Holm p=2.67e-06; effect 0.053 (paired_standardized_mean).
- BERTweet_Binary, Russian_vs_Polish: mean difference 0.016; Holm p=2.1e-23; effect 0.106 (paired_standardized_mean).
- BERTweet_Binary, Russian_vs_Ukrainian: mean difference 0.003; Holm p=0.000508; effect 0.022 (paired_standardized_mean).
- BERTweet_4Class_vs_BERTweet_Binary, same_tweets: mean difference 0.128; Holm p=0; effect 0.537 (paired_standardized_mean).

## Interpretation limits

These analyses measure discrimination of prompt languages. They do not establish detection of Russian linguistic structures.
Tweet IDs are workbook-and-row surrogate IDs because no platform tweet ID was present.
LLM artifacts, prompt wording, topic balance, source-file differences, and generation procedures may explain differences.
Question IDs are used for clustered bootstrapping; missing IDs weaken paired inference.
No threshold was fitted on cross-language test data. The main detection threshold is 0.5.
