# Phase 4: Evaluation

## Objective
Measure the trained models once on the held-out test set, understand their errors, and
explain the original 100% accuracy.

## What it does
1. **Test metrics** for every model: accuracy, and precision, recall and F1 for spam,
   average precision, and counts of ham blocked and spam missed.
2. **95% bootstrap confidence interval** for F1 (1,000 resamples), to show how much a
   difference between models can be trusted with 128 spam messages in the test set.
3. **Figures**: confusion matrix, precision-recall curves, top Logistic Regression features.
4. **Error analysis**: every misclassified test message, saved with the model's score.
5. **Leakage check**: trains the selected configuration with a random split and with a
   group split (all copies of a message on one side), on both datasets, 10 times each.
6. **Sanity check** on hand-written messages that are not from the dataset.

## Run
```bash
python Phase_4_Evaluation/phase4_evaluation.py
```

## Output (in `results/`)
`phase4_test_results.md`, `test_metrics.csv`, `confusion_matrix.png`, `precision_recall.png`,
`top_features.png`, `misclassified.csv`, `leakage_check.csv`

## Headline
Linear SVM on 1,032 unseen messages: F1 (spam) 0.964 (95% CI 0.936–0.985),
2 ham blocked and 7 spam missed. See the main [README](../README.md#key-findings) for interpretation.
