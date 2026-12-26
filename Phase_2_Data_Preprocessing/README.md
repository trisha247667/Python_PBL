# Phase 2: Data Preprocessing

## Objective
Clean the data and create a train/test split that gives an honest measurement.

## Steps
1. Drop empty messages and normalise labels to `ham` / `spam`.
2. Drop any message that appears with both labels (none in this dataset).
3. **Remove duplicates before splitting.** Otherwise copies of a message end up in both
   train and test, and the test score measures memory rather than generalisation.
4. Stratified 80/20 split with a fixed seed: 4,128 training messages and 1,032 test messages,
   both 12.5% spam. A check confirms that no message is in both.

## Text cleaning (in `common.py`)
| Function | What it does |
|---|---|
| `clean_basic` | The original approach: lowercase and remove punctuation. |
| `clean_normalized` | Undo HTML escaping, lowercase, replace emails / URLs / money / phone numbers / other numbers with `emailtoken`, `urltoken`, `moneytoken`, `phonetoken`, `numtoken`, then remove punctuation. |

Example: `T&C at www.t-c.biz 18+ 150p/min` becomes
`tc at urltoken numtoken moneytoken min`. The basic cleaner gives `tc at wwwtcbiz 18 150pmin`,
which is a one-off token the model cannot learn from.

Phase 3 compares the two cleaners with cross-validation.

**Why TF-IDF is not fitted here:** the original script fitted TF-IDF on all 1,000 rows before
splitting, so test data shaped the vocabulary. TF-IDF is now part of the model pipeline in
Phase 3 and learns only from training data.

## Run
```bash
python Phase_2_Data_Preprocessing/phase2_preprocessing.py
```

## Output
`outputs/train.csv`, `outputs/test.csv`
