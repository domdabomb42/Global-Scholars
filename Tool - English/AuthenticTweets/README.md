# U.S. election tweet sample

The current authentic-tweet sample comes from Kaggle's [US Election 2020 Tweets](https://www.kaggle.com/datasets/manchunhui/us-election-2020-tweets), version 19. `prepare_election2020.py` requests only the first 8 MiB of each of the separately compressed Biden and Trump CSV files via HTTP Range. It decompresses those bytes in memory and does not retain either full source file or a source archive. With seed 42, it samples 2,500 tweets per CSV, 5,000 total from **3,414 distinct accounts**. The saved sample spans **October 15–17, 2020**; it does not cover the dataset's full collection period.

Selection requires the published U.S. country value, a U.S. state code and coordinates, and English as the top language with detector probability at least 0.90. The script removes retweets, duplicate text and IDs, accounts identifiable by name/description/handle as political, news, or campaign accounts, and obvious promotional or automated-looking content. It caps each account at five selected posts. The exact rules, source byte ranges, SHA-256 hashes, counts, and seed are in `election2020_selection_report.json`. The first 1,000 shuffled rows are tagged `inference_1000`; the remaining 4,000 are `reserved_4000`.

From the repository root in PowerShell, if the sample needs to be recreated after removing the existing sample file:

```powershell
.\.venv\Scripts\python.exe -X utf8 'Tool - English\AuthenticTweets\prepare_election2020.py'
```

To run the completed four-class DeBERTa checkpoint on the first 1,000 sampled tweets:

```powershell
.\.venv\Scripts\python.exe -X utf8 'Tool - English\AuthenticTweets\evaluate_deberta.py'
```

This writes `election2020_deberta_predictions_first_1000.parquet` and `election2020_deberta_summary_first_1000.json`. Predictions include all four class probabilities and an Original versus non-Original grouping. This inference command leaves the reserved 4,000 untouched.

## Limitations

- The 5,000 tweets are sampled from the downloaded **prefixes**, not uniformly from the full Kaggle dataset. The source period is short and the election hashtag selection biases topic and users.
- Kaggle's CSV has no verified-account or human/bot ground-truth field. Account and spam exclusions are heuristics and cannot guarantee every politician, news organization, campaign, or bot was removed.
- A U.S. location field and coordinates do not establish citizenship, residence, or where a tweet was composed. English detection can err, especially for short or code-switched text. Published tweet and user IDs are floating-point strings and may have lost precision; the saved `account_id` hashes the screen name.
- The 1,000 inference tweets have no known prompt-condition labels. Four-class DeBERTa outputs are predictions, **not accuracy or calibrated authenticity scores**.

The earlier CMU GeoText preparation script remains for reproducibility of older model runs. The active five-class runner and DeBERTa inference script use only the election sample.
