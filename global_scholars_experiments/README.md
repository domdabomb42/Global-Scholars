# Four-class English tweet experiments

This directory is separate from the existing training code and artifacts. The trained labels remain `Original`, `NoHide`, `Hide`, and `HideSmart`. `AuthenticAmerican` and `otherLanguages` are controls. The runner reads the existing 35,051 generated tweets and does not generate new tweets.

## Run from the repository root in Windows PowerShell

The current C: drive was full during smoke testing. The reviewed checkpoint cleanup script previews 21 obsolete weight and optimizer files (about 13.1 GB) and keeps the newest completed checkpoint for each architecture/task, including the four-class BERTweet and DeBERTa pair this pipeline needs. To free space before training:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File 'global_scholars_experiments\cleanup_old_checkpoints.ps1'
powershell -NoProfile -ExecutionPolicy Bypass -File 'global_scholars_experiments\cleanup_old_checkpoints.ps1' -Execute
```

The script also removes the incomplete neural smoke checkpoint created when the drive filled. It does not remove datasets, scripts, or metrics. An automatic approval review blocked the assistant from executing the deletion, so the `-Execute` command must be run by the project owner.

```powershell
if (-not (Test-Path '.venv\Scripts\python.exe')) { py -3.11 -m venv .venv }
$gsPython = (Resolve-Path '.venv\Scripts\python.exe').Path
& $gsPython -m pip install -r 'global_scholars_experiments\requirements.txt'
& $gsPython -m spacy download en_core_web_sm
& $gsPython -m pytest -q 'global_scholars_experiments\tests'
& $gsPython -X utf8 -m global_scholars_experiments.run prepare
& $gsPython -X utf8 -m global_scholars_experiments.run all --epochs 3 --batch-size 8 --accumulation 4
```

The same `all` command resumes: completed traditional models, transformer variants, checkpoint inference, controls, robustness, and pooling are skipped; neural variants also save `resume.pt` after each epoch. Use the same output directory and seed to resume. To run one stage, replace `all` with `traditional`, `checkpoints`, `neural`, `ensembles`, `pooling`, `robustness`, `controls`, or `report`. `smoke` runs small samples without full training. Select a different `--output` directory if the source datasets or seed change.

## Short ensemble preview

Run this to compare one full weighted ensemble (BERTweet, DeBERTa, mBERT, and a small character n-gram SVM) against each of the three saved four-class transformer models:

```powershell
& $gsPython -X utf8 -m global_scholars_experiments.run preview
```

It trains only the small SVM. Transformer inference uses saved checkpoints. Half of the existing validation prompt families fit ensemble weights and calibration; the other half assess the effect. Final test rows are not used for fitting or assessment. Results go to `global_scholars_experiments\outputs\preview\report.md`, `summary.csv`, `comparison.csv`, and `results.json`. The report shows the ensemble's paired accuracy, macro F1, and binary AUROC changes against each original model. This is a directional preview with wide confidence intervals from four assessment families, not a substitute for the full experiment. The first run takes roughly 5–15 minutes on an available GPU, or 15–35 minutes on CPU; reruns reuse cached inference. `--preview-device cpu` forces CPU; `auto` chooses CPU when GPU free memory is low.

## Focused BERTweet training

This continues the **complete saved four-class BERTweet checkpoint**, including its classification head, on the full training split. Cross-entropy preserves the class task; supervised contrastive loss encourages same-class tweets from different generators and topics to have similar representations. DeBERTa and mBERT remain unchanged, and the preview SVM is reused. After training, validation families fit the ensemble's weights and temperature; separate validation families assess whether the combined predictions improve. The final test split is untouched. This trains one member, then fits a small combiner; it does not train the ensemble end to end. Set `--hours 0` to train through the specified epochs without a wall-clock limit.

```powershell
& $gsPython -X utf8 -m global_scholars_experiments.run focused --hours 0 --max-epochs 3 --batch-size 8 --accumulation 4
```

If interrupted, run the same command again. It resumes from `outputs\focused\resume.pt` at the saved optimizer step, with model, optimizer, AMP scaler, and random-number states. A checkpoint is written every 100 optimizer steps and at each completed epoch. The best calibration checkpoint is also kept as `best.pt`; reports use that checkpoint. Once three epochs finish, increase `--max-epochs` to continue training. `outputs\focused\progress.json` and `report.md` show where training stopped and the ensemble comparison. Allow several GB of free disk space for atomic checkpoints. Do not change batch size, accumulation, seed, or source data when resuming; choose a new `--output` directory for a different configuration.

## Design

- Group-aware splits follow task families and check prompt IDs, assignments, generation batches, exact text, and near-duplicate text. The prepared cache is keyed to hashes of all primary source files.
- Traditional models use training-only TF-IDF and group-aware calibration folds. Feature families are character 2–7 grams, word 1–3 grams, POS 2–5 grams, function-word frequencies, dependency triplets/distances/directions, and content-word masking. Linear SVM runs on every feature family and combination; CatBoost runs on dependency and style sets.
- Existing four-class BERTweet, DeBERTa, and mBERT checkpoints provide flat baselines. The neural variants initialize from the saved BERTweet encoder, train a new flat baseline, a hierarchical head, supervised contrastive weights 0.05/0.1/0.3, and adversarial weights 0.05/0.1/0.3. All variants share the same starting encoder. Batches for contrastive learning contain cross-generator/topic positives and generator/topic-matched hard negatives. Gradient reversal uses actual generator model IDs.
- Ensembles use validation-only weights and temperature calibration. Stacking uses group-fold predictions within validation. The three saved transformer baselines, strongest validated new neural variant, and strongest traditional model are combined.
- Pools of 1, 5, 10, 20, and 50 held-out tweets are disjoint within each size and stay within a generator, task family, and true class. Confidence intervals resample task-family clusters. Attention pooling trains on training pools only. Pool results include majority, probability, logit, stylometric, and embedding pooling when corresponding vectors exist.
- Robustness includes generator holdouts, topic holdouts, the existing family holdout, and text perturbations. Other-language English and the saved 2020 election sample supply control false-positive rates. The latter is a heuristic English human-tweet sample and cannot prove authorship of every tweet.

Detailed JSON files contain per-class metrics, confusion matrices, calibration, generator breakdowns, and clustered confidence intervals. `summary.csv`, `summary.json`, `pooling_summary.csv`, and `report.md` consolidate the run. Each model file includes its training and inference time. No historical analysis runs.

## Runtime and hardware

The full run has eight new transformer variants over three epochs, three reused transformer checkpoints, traditional feature and robustness experiments, and learned pooling. Budget approximately **20–40 hours** on an RTX 3060 6 GB, with **at least 10 GB free disk space** for cached features, embeddings, and checkpoints. The range is an estimate; the first epoch logs and saved `train_seconds` give a machine-specific rate. The defaults use CUDA mixed precision, dynamic padding, batch size 8, and gradient accumulation of 4. If CUDA runs out of memory, use `--batch-size 4 --accumulation 8` in a new output directory. No lengthy training starts during setup or smoke testing.
