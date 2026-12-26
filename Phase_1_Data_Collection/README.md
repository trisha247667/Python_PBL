# Phase 1: Data Collection

## Objective
Get a real, labelled dataset and check its quality before any modelling.

## Files
| File | Description |
|---|---|
| `sms_spam_collection.csv` | **Used.** UCI SMS Spam Collection v.1: 5,574 messages, columns `label` (ham/spam) and `message`. |
| `spam_dataset_1000.csv` | Original project file. **Not used**: 1,000 rows but only 94 unique messages (10 unique ham). Kept to show the leakage problem in Phase 4. |
| `phase1_data_collection.py` | Loads both files, checks columns, missing values, duplicates, conflicting labels and class balance. |

Source and citation: see the main [README](../README.md#dataset).

## Run
```bash
python Phase_1_Data_Collection/phase1_data_collection.py
```

## Output
- `results/phase1_data_report.md`: quality numbers for both datasets
- `results/class_balance.png`

## Findings
- No missing values and no message carries both labels.
- 403 duplicate rows, which Phase 2 removes.
- After de-duplication, 87% ham and 13% spam. This imbalance is why accuracy alone is misleading.
- Spam messages are much longer (median 149 characters, against 52 for ham).
