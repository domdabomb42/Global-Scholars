# Cross-language evaluation

Models evaluated: BERTweet_4Class, BERTweet_Binary.
Predictions: 8 model–tweet records over 4 unique responses.

## Dataset

English workbooks provide the matched prompt-language control.
Source suffixes 01/02/03 are file variants; no independent prompting-condition metadata was found.
Missing language/variant files: Arabic_01, Arabic_02, Arabic_03, Polish_01, Polish_02, Polish_03, Ukrainian_01, Ukrainian_02, Ukrainian_03.
Malformed/missing responses: 0.
Exact train/validation text overlaps excluded: 0.
Duplicate response texts (retained when IDs differ): 0.

## Detection rates at threshold 0.5

- BERTweet_4Class, English: 2 responses, rate 1.000, mean score 0.999.
- BERTweet_4Class, Russian: 2 responses, rate 1.000, mean score 0.910.
- BERTweet_Binary, English: 2 responses, rate 1.000, mean score 0.933.
- BERTweet_Binary, Russian: 2 responses, rate 1.000, mean score 0.626.

## Specificity

- BERTweet_4Class, Russian_vs_English: AUROC 0.000, AUPRC 0.417, balanced accuracy 0.500.
- BERTweet_4Class, All_foreign_vs_English: AUROC 0.000, AUPRC 0.417, balanced accuracy 0.500.
- BERTweet_Binary, Russian_vs_English: AUROC 0.000, AUPRC 0.417, balanced accuracy 0.500.
- BERTweet_Binary, All_foreign_vs_English: AUROC 0.000, AUPRC 0.417, balanced accuracy 0.500.
Highest measured foreign-versus-English AUROC: BERTweet_4Class.

## Statistical comparisons

- BERTweet_4Class_vs_BERTweet_Binary, same_tweets: mean difference 0.175; Holm p=0.125; effect 1.222 (paired_standardized_mean).

## Interpretation limits

These analyses measure discrimination of prompt languages. They do not establish detection of Russian linguistic structures.
Tweet IDs are workbook-and-row surrogate IDs because no platform tweet ID was present.
LLM artifacts, prompt wording, topic balance, source-file differences, and generation procedures may explain differences.
Question IDs are used for clustered bootstrapping; missing IDs weaken paired inference.
No threshold was fitted on cross-language test data. The main detection threshold is 0.5.
