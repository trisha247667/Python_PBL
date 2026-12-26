# SMS / Email Spam Detection (Python PBL)

A machine learning spam filter built in four phases: data collection, preprocessing,
model training and evaluation. It compares Naive Bayes, Logistic Regression and a linear
SVM against a majority-class baseline, picks one using cross-validation only, and
reports its performance once on a held-out test set.

**Result:** the selected Linear SVM catches **94.5% of spam** while wrongly blocking
**2 of 904 normal messages** (0.2%) on unseen test data. Its F1 score for the spam class
is **0.964** (95% CI 0.936–0.985).

## Quick start

```bash
pip install -r requirements.txt
python run_all.py                     # runs Phases 1-4 (under a minute)
python predict.py "WINNER! Claim your £1000 prize at www.win.com"
streamlit run app.py                  # web demo at http://localhost:8501
python -m pytest -q                   # 13 checks
```

Every script runs from the repository root. A fixed random seed (`common.py`) makes runs repeatable.

## Web demo

`app.py` is a Streamlit app. Type a message and it shows whether the model thinks it is
spam, how confident it is, and which words pushed the decision each way. A "borderline"
warning appears when the score is close to the decision boundary.

![Web demo](docs/web_demo.png)

When it starts, the app rebuilds the model Phase 3 selected (`results/best_model_config.json`),
trains it on the same training split and measures it on the same test split, so the numbers in
the sidebar match the results below. This takes about a second, and no pickled model file has to
be committed. Pickled models can break when the server runs a different scikit-learn version.

## Project structure

```
common.py                      shared paths, settings, text-cleaning functions
plot_style.py                  one colour-blind-safe style for all figures
run_all.py                     runs every phase in order
predict.py                     classify new messages with the selected model
app.py                         Streamlit web demo
Phase_1_Data_Collection/       raw data + quality report
Phase_2_Data_Preprocessing/    cleaning, de-duplication, stratified train/test split
Phase_3_Model_Training/        pipelines, cross-validated hyperparameter search
Phase_4_Evaluation/            test metrics, figures, error analysis, leakage check
tests/                         pytest checks for cleaning, splitting, the saved model and the web demo
docs/                          screenshot of the web demo
results/                       metrics and figures (committed)
outputs/                       train/test CSVs and trained models (generated, git-ignored)
```

## Dataset

**SMS Spam Collection v.1** (UCI Machine Learning Repository): 5,574 real English SMS
messages labelled ham or spam, collected in 2011, mostly from the UK and Singapore.
After removing duplicates there are 5,160 unique messages, of which 12.5% are spam.

- Citation: T. A. Almeida, J. M. Gómez Hidalgo, A. Yamakami, *Contributions to the Study
  of SMS Spam Filtering: New Collection and Results*, Proc. ACM DocEng 2011.
- This copy came from a public GitHub mirror (`justmarkham/pycon-2016-tutorial`, `data/sms.tsv`)
  and was converted to CSV. Its counts (5,574 messages, 747 spam) match the published dataset.
- Licence: as published by UCI (CC BY 4.0). Cite the authors above if you reuse it.

The original `spam_dataset_1000.csv` is kept in Phase 1 only to show why it was replaced.
It has 1,000 rows but only 94 different messages, and the 513 "ham" rows are just
**10 sentences** repeated. Its source is not documented.

## Method

| Step | What and why |
|---|---|
| De-duplicate before splitting | So that no message appears in both training and test data. |
| Stratified 80/20 split | Both sets keep the 12.5% spam ratio. The test set (1,032 messages) is used only in Phase 4. |
| Pipeline: TF-IDF → classifier | TF-IDF is fitted inside each cross-validation fold, so the validation data never shapes the vocabulary. The saved model takes raw text. |
| Text normalisation | URLs, phone numbers, amounts of money, emails and other numbers are replaced with placeholder words (`urltoken`, `phonetoken`, ...) before punctuation is removed. This was tested against the original "lowercase and strip punctuation" cleaning rather than assumed to help. |
| Model selection | Stratified 5-fold CV on the training set, choosing by **F1 for spam**. Accuracy is not used because always predicting "ham" already scores 87.6%. |

## Results

Cross-validation on the training set (mean ± std over 5 folds):

| Model | CV F1 (spam) | Best settings |
|---|---|---|
| Linear SVM | 0.955 ± 0.020 | C=10, unigrams+bigrams, normalised text |
| Logistic Regression | 0.952 ± 0.023 | C=1000, unigrams, normalised text |
| Naive Bayes | 0.943 ± 0.018 | alpha=0.1, unigrams+bigrams, normalised text |
| Baseline (always ham) | 0.000 | – |

Held-out test set (1,032 messages: 128 spam, 904 ham):

| Model | Accuracy | Precision | Recall | F1 (spam) | 95% CI for F1 | Ham blocked | Spam missed |
|---|---|---|---|---|---|---|---|
| Baseline (always ham) | 0.876 | – | 0.000 | 0.000 | – | 0 | 128 |
| Naive Bayes | 0.985 | 0.983 | 0.898 | 0.939 | 0.904–0.968 | 2 | 13 |
| Logistic Regression | 0.985 | 0.945 | 0.938 | 0.941 | 0.906–0.969 | 7 | 8 |
| **Linear SVM (selected)** | **0.991** | **0.984** | **0.945** | **0.964** | 0.936–0.985 | 2 | 7 |

Full details are in [`results/phase4_test_results.md`](results/phase4_test_results.md).

| | |
|---|---|
| ![Confusion matrix](results/confusion_matrix.png) | ![Precision-recall curves](results/precision_recall.png) |
| ![Top features](results/top_features.png) | ![Class balance](results/class_balance.png) |

## Key findings

1. **The original 100% accuracy came from leakage, not learning.** On `spam_dataset_1000.csv`,
   98% of test rows also appeared in training. When every copy of a message is kept on the
   same side of the split, accuracy drops to 0.87 ± 0.21 (`results/leakage_check.csv`).
   On the UCI data, duplicates are only 7% of rows, so their effect there is small.
2. **Normalisation helps all three models.** Best CV F1 rose by 0.007–0.027
   (`results/phase3_cleaning_ablation.csv`). Phone numbers, money amounts and URLs are
   the three strongest spam signals.
3. **The models are close.** The test-set confidence intervals overlap, so the data does not
   show that Linear SVM is truly better than Logistic Regression. Either is a reasonable choice.
4. **A dataset artefact was found and removed.** 309 ham messages (and no spam) contain an
   anonymisation placeholder, `&lt;#&gt;`. At first the model used it as its strongest "ham"
   word, which would never help on real messages. The cleaner now maps it to `numtoken`.
5. **Some "errors" may be label errors.** For example, "Sorry I missed your call... I'm on
   07090201529" is labelled spam, and one message advertising a free-SMS website is labelled
   ham. The labels were left unchanged, but this sets a ceiling on any measured score.

## Limitations

- **Old and narrow data.** 2011 UK/Singapore SMS. On hand-written examples, the model flagged
  a normal OTP message ("Your OTP for login is 482113...") as spam, because long numbers almost
  always mean spam in this data. Modern phishing, Indian SMS formats, Hinglish and email are
  not represented.
- **SMS, not email.** The project began as email spam detection. The methods carry over, but
  results on email would need an email dataset (for example Enron-Spam) to confirm.
- **One test split.** The bootstrap CI shows the uncertainty from test-set size, but not from
  the choice of split.
- **Fixed threshold.** The SVM uses its default boundary. A real filter would pick a threshold
  based on how costly a blocked real message is compared with a missed spam (see the
  precision-recall curve).

## Possible next steps

- Test on a modern or Indian SMS dataset to measure how the model copes with newer messages.
- Choose the decision threshold for a target false-positive rate, and calibrate scores into probabilities.
- Try character n-grams, which handle "fr33" or "W1NNER" style spelling.
- Compare against a small transformer (for example DistilBERT) and weigh the accuracy gain against cost.
